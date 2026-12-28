(function (root) {
    "use strict";

    var MAX_SEQ_LEN = 256;
    var DEFAULT_VOCAB_SIZE = 49152;
    var WEIGHT_BYTES_FALLBACK = 103668480;
    var IDB_CHUNK_SIZE = 4 * 1024 * 1024;
    var IDB_DB_NAME = "POCKET";
    var IDB_STORE_NAME = "weights";
    var IDB_META_STORE = "meta";
    var IDB_DB_VERSION = 2;
    var IDB_MANIFEST_ID = "manifest";
    var IDB_MANIFEST_VERSION = 2;
    var MEGABYTE = 1000000;
    var APP_VERSION = "v8";
    var SHELL_CACHE_NAME = "pocket-shell-v8";
    var FNV_OFFSET = 2166136261;
    var FNV_PRIME = 16777619;
    var UINT32_MAX = 4294967295;

    function weightChecksum(bytes, seed) {
        var h = (typeof seed === "number" ? seed : FNV_OFFSET) | 0;
        var length = typeof bytes.byteLength === "number" ? bytes.byteLength : bytes.length;
        for (var i = 0; i < length; i += 1) {
            h = Math.imul(h ^ bytes[i], FNV_PRIME);
        }
        return h >>> 0;
    }

    function combineChunkChecksum(total, chunkChecksum) {
        var h = (typeof total === "number" ? total : FNV_OFFSET) | 0;
        var value = chunkChecksum | 0;
        h = Math.imul(h ^ (value & 0xff), FNV_PRIME);
        h = Math.imul(h ^ ((value >>> 8) & 0xff), FNV_PRIME);
        h = Math.imul(h ^ ((value >>> 16) & 0xff), FNV_PRIME);
        h = Math.imul(h ^ ((value >>> 24) & 0xff), FNV_PRIME);
        return h >>> 0;
    }

    function isUint32(value) {
        return (
            typeof value === "number" &&
            isFinite(value) &&
            Math.floor(value) === value &&
            value >= 0 &&
            value <= UINT32_MAX
        );
    }

    function namedError(name, message) {
        var error = new Error(message);
        error.name = name;
        return error;
    }

    function errorNameOf(error) {
        if (!error) {
            return "Error";
        }
        if (error.name && error.name !== "Error") {
            return String(error.name);
        }
        return error.message ? String(error.message) : "Error";
    }

    function planWeightChunks(totalBytes, chunkSize) {
        assert(
            typeof totalBytes === "number" && isFinite(totalBytes) && totalBytes > 0,
            "totalBytes must be positive"
        );
        assert(
            typeof chunkSize === "number" && isFinite(chunkSize) && chunkSize > 0,
            "chunkSize must be positive"
        );
        totalBytes = Math.floor(totalBytes);
        chunkSize = Math.floor(chunkSize);
        var chunks = [];
        var offset = 0;
        var index = 0;
        while (offset < totalBytes) {
            var length = Math.min(chunkSize, totalBytes - offset);
            chunks.push({ index: index, offset: offset, length: length });
            offset += length;
            index += 1;
        }
        return chunks;
    }

    function buildWeightManifest(totalBytes, chunkSize, chunkChecksums, totalChecksum) {
        var chunks = planWeightChunks(totalBytes, chunkSize);
        var checksums = [];
        for (var i = 0; i < chunks.length; i += 1) {
            checksums.push(
                Array.isArray(chunkChecksums) && isUint32(chunkChecksums[i])
                    ? chunkChecksums[i]
                    : 0
            );
        }
        return {
            totalBytes: Math.floor(totalBytes),
            chunkSize: Math.floor(chunkSize),
            chunkCount: chunks.length,
            version: IDB_MANIFEST_VERSION,
            chunkChecksums: checksums,
            totalChecksum: isUint32(totalChecksum) ? totalChecksum : 0,
        };
    }

    function validateStoredManifest(manifest, expectedTotalBytes) {
        if (!manifest || typeof manifest !== "object") {
            return "missing manifest";
        }
        if (manifest.version !== IDB_MANIFEST_VERSION) {
            return "manifest version " + manifest.version + " != " + IDB_MANIFEST_VERSION;
        }
        if (
            typeof manifest.totalBytes !== "number" ||
            typeof manifest.chunkSize !== "number" ||
            typeof manifest.chunkCount !== "number" ||
            !isFinite(manifest.totalBytes) ||
            !isFinite(manifest.chunkSize) ||
            !isFinite(manifest.chunkCount) ||
            manifest.totalBytes <= 0 ||
            manifest.chunkSize <= 0
        ) {
            return "manifest bounds invalid";
        }
        if (
            manifest.totalBytes !== Math.floor(manifest.totalBytes) ||
            manifest.chunkSize !== Math.floor(manifest.chunkSize)
        ) {
            return "manifest non-integer";
        }
        if (expectedTotalBytes && manifest.totalBytes !== expectedTotalBytes) {
            return "manifest totalBytes " + manifest.totalBytes + " != " + expectedTotalBytes;
        }
        var expectedCount = Math.ceil(manifest.totalBytes / manifest.chunkSize);
        if (manifest.chunkCount !== expectedCount) {
            return "manifest chunkCount " + manifest.chunkCount + " != " + expectedCount;
        }
        if (!Array.isArray(manifest.chunkChecksums)) {
            return "manifest chunkChecksums missing";
        }
        if (manifest.chunkChecksums.length !== expectedCount) {
            return (
                "manifest chunkChecksums length " +
                manifest.chunkChecksums.length +
                " != " +
                expectedCount
            );
        }
        for (var i = 0; i < expectedCount; i += 1) {
            if (!isUint32(manifest.chunkChecksums[i])) {
                return "manifest chunkChecksum " + i + " invalid";
            }
        }
        if (!isUint32(manifest.totalChecksum)) {
            return "manifest totalChecksum invalid";
        }
        return null;
    }

    function chunkEntryByteLength(entry) {
        if (!entry || !entry.chunk) {
            return -1;
        }
        var chunk = entry.chunk;
        if (typeof chunk.byteLength === "number") {
            return chunk.byteLength;
        }
        if (typeof chunk.length === "number") {
            return chunk.length;
        }
        return -1;
    }

    function formatMegabytes(bytes) {
        return (bytes / MEGABYTE).toFixed(1);
    }

    function formatStorageStatus(state) {
        if (!state || state.status === "checking") {
            return "Storage: Checking...";
        }
        if (state.status === "local") {
            var manifest = state.manifest || {};
            var chunkCount =
                typeof manifest.chunkCount === "number"
                    ? manifest.chunkCount
                    : state.storedChunkCount;
            var totalBytes =
                typeof manifest.totalBytes === "number"
                    ? manifest.totalBytes
                    : state.storedBytes;
            return (
                "Storage: Local (" +
                formatMegabytes(totalBytes) +
                " MB, " +
                chunkCount +
                " chunks)"
            );
        }
        if (state.status === "missing") {
            return "Storage: Online";
        }
        if (state.status === "partial") {
            var details = [];
            if (typeof state.storedChunkCount === "number") {
                details.push(state.storedChunkCount + " chunks");
            }
            if (typeof state.storedBytes === "number") {
                details.push(formatMegabytes(state.storedBytes) + " MB");
            }
            if (state.reason) {
                details.push(state.reason);
            }
            var partial = "Storage: Partial";
            if (details.length > 0) {
                partial += " (" + details.join(", ") + ")";
            }
            if (state.wiped) {
                partial += " — wiped, re-sync needed";
            }
            return partial;
        }
        if (state.status === "ram-only") {
            var total =
                typeof state.totalBytes === "number"
                    ? state.totalBytes
                    : WEIGHT_BYTES_FALLBACK;
            var stored = typeof state.storedBytes === "number" ? state.storedBytes : 0;
            return (
                "Storage: RAM-only (IDB failed: " +
                (state.errorName || "StorageError") +
                " at " +
                formatMegabytes(stored) +
                "/" +
                formatMegabytes(total) +
                " MB)"
            );
        }
        if (state.status === "error") {
            return "Storage: Error (" + (state.errorName || "IndexedDB unavailable") + ")";
        }
        if (state.status === "file") {
            var fileBytes =
                typeof state.totalBytes === "number"
                    ? state.totalBytes
                    : WEIGHT_BYTES_FALLBACK;
            return (
                "Storage: File (" +
                formatMegabytes(fileBytes) +
                " MB, loaded from Files; IDB untouched)"
            );
        }
        return "Storage: " + state.status;
    }

    function toHexByte(value) {
        var hex = (value & 0xff).toString(16);
        return hex.length < 2 ? "0" + hex : hex;
    }

    function formatLoadDiagnostic(path, ptr, memoryBuffer, byteLength) {
        var safePtr = ptr >>> 0;
        var view;
        try {
            view = new Uint8Array(memoryBuffer, safePtr, byteLength);
        } catch (error) {
            return (
                "Load: path=" +
                path +
                " ptr=" +
                safePtr +
                " first4=unreadable nz=0/" +
                byteLength
            );
        }
        var first4 =
            (byteLength > 0 ? toHexByte(view[0]) : "00") +
            (byteLength > 1 ? toHexByte(view[1]) : "00") +
            (byteLength > 2 ? toHexByte(view[2]) : "00") +
            (byteLength > 3 ? toHexByte(view[3]) : "00");
        var nonzero = 0;
        for (var i = 0; i < byteLength; i += 1) {
            if (view[i] !== 0) {
                nonzero += 1;
            }
        }
        return (
            "Load: path=" +
            path +
            " ptr=" +
            safePtr +
            " first4=" +
            first4 +
            " nz=" +
            nonzero +
            "/" +
            byteLength
        );
    }

    function getIndexedDB() {
        if (typeof indexedDB !== "undefined" && indexedDB) {
            return indexedDB;
        }
        if (
            typeof window !== "undefined" &&
            (window.indexedDB || window.webkitIndexedDB)
        ) {
            return window.indexedDB || window.webkitIndexedDB;
        }
        if (
            typeof self !== "undefined" &&
            (self.indexedDB || self.webkitIndexedDB)
        ) {
            return self.indexedDB || self.webkitIndexedDB;
        }
        return null;
    }

    function openWeightDb() {
        var idb = getIndexedDB();
        if (!idb) {
            return Promise.reject(namedError("NotSupportedError", "IndexedDB not supported"));
        }
        var request;
        try {
            request = idb.open(IDB_DB_NAME, IDB_DB_VERSION);
        } catch (error) {
            return Promise.reject(error);
        }
        return new Promise(function (resolve, reject) {
            request.onupgradeneeded = function () {
                var db = request.result;
                var tx = request.transaction;
                if (!db.objectStoreNames.contains(IDB_STORE_NAME)) {
                    db.createObjectStore(IDB_STORE_NAME, { keyPath: "id" });
                } else if (tx) {
                    tx.objectStore(IDB_STORE_NAME).clear();
                }
                if (!db.objectStoreNames.contains(IDB_META_STORE)) {
                    db.createObjectStore(IDB_META_STORE, { keyPath: "id" });
                } else if (tx) {
                    tx.objectStore(IDB_META_STORE).clear();
                }
            };
            request.onerror = function () {
                reject(request.error || namedError("IDBOpenError", "IndexedDB open failed"));
            };
            request.onblocked = function () {
                reject(namedError("IDBBlockedError", "IndexedDB open blocked"));
            };
            request.onsuccess = function () {
                var db = request.result;
                db.onversionchange = function () {
                    try {
                        db.close();
                    } catch (ignored) {}
                };
                resolve(db);
            };
        });
    }

    function getEntry(db, storeName, key) {
        return new Promise(function (resolve, reject) {
            var tx;
            try {
                tx = db.transaction([storeName], "readonly");
            } catch (error) {
                reject(error);
                return;
            }
            var req;
            try {
                req = tx.objectStore(storeName).get(key);
            } catch (error) {
                reject(error);
                return;
            }
            req.onsuccess = function () {
                resolve(req.result || null);
            };
            req.onerror = function () {
                reject(req.error || namedError("IDBReadError", "IndexedDB read failed"));
            };
        });
    }

    function countStore(db, storeName) {
        return new Promise(function (resolve, reject) {
            var tx;
            try {
                tx = db.transaction([storeName], "readonly");
            } catch (error) {
                reject(error);
                return;
            }
            var req;
            try {
                req = tx.objectStore(storeName).count();
            } catch (error) {
                reject(error);
                return;
            }
            req.onsuccess = function () {
                resolve(req.result);
            };
            req.onerror = function () {
                reject(req.error || namedError("IDBReadError", "IndexedDB count failed"));
            };
        });
    }

    function putEntry(db, storeName, record) {
        return new Promise(function (resolve, reject) {
            var tx;
            try {
                tx = db.transaction([storeName], "readwrite");
            } catch (error) {
                reject(error);
                return;
            }
            var settled = false;
            var requestError = null;
            function fail(error) {
                if (!settled) {
                    settled = true;
                    reject(error);
                }
            }
            tx.oncomplete = function () {
                if (!settled) {
                    settled = true;
                    resolve();
                }
            };
            tx.onerror = function () {
                fail(
                    requestError ||
                        tx.error ||
                        namedError("IDBTransactionError", "IndexedDB write failed")
                );
            };
            tx.onabort = function () {
                fail(
                    requestError ||
                        tx.error ||
                        namedError("IDBAbortError", "IndexedDB write aborted")
                );
            };
            try {
                var req = tx.objectStore(storeName).put(record);
                req.onerror = function () {
                    requestError = req.error || null;
                };
            } catch (error) {
                fail(error);
            }
        });
    }

    function clearStores(db) {
        return new Promise(function (resolve, reject) {
            var tx;
            try {
                tx = db.transaction([IDB_STORE_NAME, IDB_META_STORE], "readwrite");
            } catch (error) {
                reject(error);
                return;
            }
            var settled = false;
            var requestError = null;
            function fail(error) {
                if (!settled) {
                    settled = true;
                    reject(error);
                }
            }
            tx.oncomplete = function () {
                if (!settled) {
                    settled = true;
                    resolve();
                }
            };
            tx.onerror = function () {
                fail(
                    requestError ||
                        tx.error ||
                        namedError("IDBTransactionError", "IndexedDB clear failed")
                );
            };
            tx.onabort = function () {
                fail(
                    requestError ||
                        tx.error ||
                        namedError("IDBAbortError", "IndexedDB clear aborted")
                );
            };
            try {
                var weightsReq = tx.objectStore(IDB_STORE_NAME).clear();
                weightsReq.onerror = function () {
                    requestError = weightsReq.error || null;
                };
                var metaReq = tx.objectStore(IDB_META_STORE).clear();
                metaReq.onerror = function () {
                    requestError = metaReq.error || null;
                };
            } catch (error) {
                fail(error);
            }
        });
    }

    async function readStoredManifest(db) {
        var record = await getEntry(db, IDB_META_STORE, IDB_MANIFEST_ID);
        if (!record || !record.manifest) {
            return null;
        }
        return record.manifest;
    }

    async function checkStoredWeights(db, expectedTotalBytes) {
        var manifest = await readStoredManifest(db);
        var storedChunkCount = await countStore(db, IDB_STORE_NAME);
        if (!manifest) {
            if (storedChunkCount === 0) {
                return { status: "missing", storedChunkCount: 0, storedBytes: 0 };
            }
            return {
                status: "partial",
                reason: "missing manifest",
                storedChunkCount: storedChunkCount,
                storedBytes: 0,
            };
        }
        var invalid = validateStoredManifest(manifest, expectedTotalBytes);
        if (invalid) {
            return {
                status: "partial",
                reason: invalid,
                storedChunkCount: storedChunkCount,
                storedBytes: 0,
                manifest: manifest,
            };
        }
        if (storedChunkCount !== manifest.chunkCount) {
            return {
                status: "partial",
                reason:
                    "chunk count " + storedChunkCount + " != " + manifest.chunkCount,
                storedChunkCount: storedChunkCount,
                storedBytes: 0,
                manifest: manifest,
            };
        }
        var plan = planWeightChunks(manifest.totalBytes, manifest.chunkSize);
        var totalBytes = 0;
        var seen = 0;
        var combinedChecksum = FNV_OFFSET;
        for (var index = 0; index < plan.length; index += 1) {
            var entry = await getEntry(db, IDB_STORE_NAME, index);
            if (!entry) {
                return {
                    status: "partial",
                    reason: "missing chunk " + index,
                    storedChunkCount: seen,
                    storedBytes: totalBytes,
                    manifest: manifest,
                };
            }
            var length = chunkEntryByteLength(entry);
            if (length !== plan[index].length) {
                return {
                    status: "partial",
                    reason:
                        "chunk " +
                        index +
                        " length " +
                        length +
                        " != " +
                        plan[index].length,
                    storedChunkCount: seen,
                    storedBytes: totalBytes,
                    manifest: manifest,
                };
            }
            var bytes =
                entry.chunk instanceof Uint8Array
                    ? entry.chunk
                    : new Uint8Array(entry.chunk);
            if (bytes.byteLength !== plan[index].length) {
                return {
                    status: "partial",
                    reason:
                        "chunk " +
                        index +
                        " length " +
                        bytes.byteLength +
                        " != " +
                        plan[index].length,
                    storedChunkCount: seen,
                    storedBytes: totalBytes,
                    manifest: manifest,
                };
            }
            var chunkHash = weightChecksum(bytes);
            bytes = null;
            entry = null;
            if (chunkHash !== manifest.chunkChecksums[index]) {
                return {
                    status: "partial",
                    reason: "chunk " + index + " checksum mismatch",
                    storedChunkCount: seen,
                    storedBytes: totalBytes,
                    manifest: manifest,
                };
            }
            combinedChecksum = combineChunkChecksum(combinedChecksum, chunkHash);
            seen += 1;
            totalBytes += length;
        }
        if (totalBytes !== manifest.totalBytes) {
            return {
                status: "partial",
                reason: "byte sum " + totalBytes + " != " + manifest.totalBytes,
                storedChunkCount: seen,
                storedBytes: totalBytes,
                manifest: manifest,
            };
        }
        if (combinedChecksum !== manifest.totalChecksum) {
            return {
                status: "partial",
                reason: "total checksum mismatch",
                storedChunkCount: seen,
                storedBytes: totalBytes,
                manifest: manifest,
            };
        }
        return {
            status: "local",
            manifest: manifest,
            storedChunkCount: seen,
            storedBytes: totalBytes,
        };
    }

    async function idbCheckWeights(expectedTotalBytes) {
        var db = await openWeightDb();
        try {
            var state = await checkStoredWeights(db, expectedTotalBytes);
            if (state.status === "partial") {
                try {
                    await clearStores(db);
                    state.wiped = true;
                } catch (wipeError) {
                    state.wipeError = errorNameOf(wipeError);
                }
            }
            return state;
        } finally {
            try {
                db.close();
            } catch (ignored) {}
        }
    }

    function idbHasWeights() {
        return idbCheckWeights().then(function (state) {
            return state.status === "local";
        });
    }

    async function idbLoadWeightsInto(memoryBuffer, ptr, expectedTotalBytes, callbacks) {
        assert(expectedTotalBytes > 0, "expectedTotalBytes must be positive");
        var db = await openWeightDb();
        try {
            var manifest = await readStoredManifest(db);
            var storedChunkCount = await countStore(db, IDB_STORE_NAME);
            if (!manifest) {
                if (storedChunkCount === 0) {
                    return { status: "missing", storedChunkCount: 0, storedBytes: 0 };
                }
                await clearStores(db);
                return {
                    status: "partial",
                    reason: "missing manifest",
                    storedChunkCount: storedChunkCount,
                    storedBytes: 0,
                    wiped: true,
                };
            }
            var invalid = validateStoredManifest(manifest, expectedTotalBytes);
            if (invalid) {
                await clearStores(db);
                return {
                    status: "partial",
                    reason: invalid,
                    storedChunkCount: storedChunkCount,
                    storedBytes: 0,
                    manifest: manifest,
                    wiped: true,
                };
            }
            if (storedChunkCount !== manifest.chunkCount) {
                await clearStores(db);
                return {
                    status: "partial",
                    reason:
                        "chunk count " +
                        storedChunkCount +
                        " != " +
                        manifest.chunkCount,
                    storedChunkCount: storedChunkCount,
                    storedBytes: 0,
                    manifest: manifest,
                    wiped: true,
                };
            }
            var plan = planWeightChunks(manifest.totalBytes, manifest.chunkSize);
            var view = new Uint8Array(memoryBuffer, ptr, manifest.totalBytes);
            var loaded = 0;
            var combinedChecksum = FNV_OFFSET;
            for (var index = 0; index < plan.length; index += 1) {
                var entry = await getEntry(db, IDB_STORE_NAME, index);
                var length = chunkEntryByteLength(entry);
                if (!entry || length !== plan[index].length) {
                    await clearStores(db);
                    return {
                        status: "partial",
                        reason: "corrupt chunk " + index,
                        storedChunkCount: index,
                        storedBytes: loaded,
                        manifest: manifest,
                        wiped: true,
                    };
                }
                var bytes =
                    entry.chunk instanceof Uint8Array
                        ? entry.chunk
                        : new Uint8Array(entry.chunk);
                if (bytes.byteLength !== plan[index].length) {
                    await clearStores(db);
                    return {
                        status: "partial",
                        reason: "corrupt chunk " + index,
                        storedChunkCount: index,
                        storedBytes: loaded,
                        manifest: manifest,
                        wiped: true,
                    };
                }
                var chunkHash = weightChecksum(bytes);
                if (chunkHash !== manifest.chunkChecksums[index]) {
                    bytes = null;
                    entry = null;
                    await clearStores(db);
                    return {
                        status: "partial",
                        reason: "chunk " + index + " checksum mismatch",
                        storedChunkCount: index,
                        storedBytes: loaded,
                        manifest: manifest,
                        wiped: true,
                    };
                }
                view.set(bytes, loaded);
                loaded += bytes.byteLength;
                combinedChecksum = combineChunkChecksum(combinedChecksum, chunkHash);
                bytes = null;
                entry = null;
                if (callbacks && callbacks.onProgress) {
                    callbacks.onProgress(loaded, manifest.totalBytes);
                }
            }
            if (loaded !== manifest.totalBytes) {
                await clearStores(db);
                return {
                    status: "partial",
                    reason: "byte sum " + loaded + " != " + manifest.totalBytes,
                    storedChunkCount: plan.length,
                    storedBytes: loaded,
                    manifest: manifest,
                    wiped: true,
                };
            }
            if (combinedChecksum !== manifest.totalChecksum) {
                await clearStores(db);
                return {
                    status: "partial",
                    reason: "total checksum mismatch",
                    storedChunkCount: plan.length,
                    storedBytes: loaded,
                    manifest: manifest,
                    wiped: true,
                };
            }
            return {
                status: "local",
                manifest: manifest,
                storedChunkCount: plan.length,
                storedBytes: loaded,
            };
        } finally {
            try {
                db.close();
            } catch (ignored) {}
        }
    }

    async function idbWipeWeights() {
        var db = await openWeightDb();
        try {
            await clearStores(db);
        } finally {
            try {
                db.close();
            } catch (ignored) {}
        }
    }

    function createWeightWriter(totalBytes, chunkSize, hooks) {
        var plan = planWeightChunks(totalBytes, chunkSize);
        var manifest = buildWeightManifest(totalBytes, chunkSize);
        var db = null;
        var failed = false;
        var finalized = false;
        var manifestStored = false;
        var failureName = null;
        var storedBytes = 0;
        var storedAtFailure = 0;
        var storedChunkCount = 0;
        var nextIndex = 0;
        var pending = [];
        var pendingBytes = 0;
        var combinedChecksum = FNV_OFFSET;

        function report(state) {
            if (hooks && hooks.onState) {
                try {
                    hooks.onState(state);
                } catch (ignored) {}
            }
        }

        function getState() {
            if (!failed && manifestStored) {
                return {
                    status: "local",
                    manifest: manifest,
                    storedChunkCount: plan.length,
                    storedBytes: totalBytes,
                };
            }
            if (failed) {
                return {
                    status: "ram-only",
                    errorName: failureName,
                    storedBytes: storedAtFailure,
                    totalBytes: totalBytes,
                    chunkCount: plan.length,
                };
            }
            return {
                status: "partial",
                reason: "incomplete",
                storedChunkCount: storedChunkCount,
                storedBytes: storedBytes,
                manifest: manifest,
            };
        }

        async function fail(error) {
            if (failed) {
                return getState();
            }
            failed = true;
            failureName = errorNameOf(error);
            storedAtFailure = storedBytes;
            pending = [];
            pendingBytes = 0;
            if (db) {
                var closing = db;
                db = null;
                try {
                    await clearStores(closing);
                } catch (ignored) {}
                try {
                    closing.close();
                } catch (ignored2) {}
            }
            var state = getState();
            report(state);
            return state;
        }

        async function start() {
            if (plan.length === 0 || failed) {
                return getState();
            }
            try {
                db = await openWeightDb();
                await clearStores(db);
            } catch (error) {
                await fail(error);
            }
            return getState();
        }

        function takeBucket(needed) {
            var bucket = new Uint8Array(needed);
            var written = 0;
            while (written < needed) {
                var head = pending[0];
                var remaining = needed - written;
                if (head.byteLength <= remaining) {
                    bucket.set(head, written);
                    written += head.byteLength;
                    pending.shift();
                } else {
                    bucket.set(head.subarray(0, remaining), written);
                    pending[0] = head.subarray(remaining);
                    written += remaining;
                }
            }
            pendingBytes -= needed;
            return bucket;
        }

        async function commitBucket(bucket, index) {
            if (failed) {
                return;
            }
            try {
                var chunkChecksum = weightChecksum(bucket);
                await putEntry(db, IDB_STORE_NAME, {
                    id: index,
                    chunk: bucket,
                    total_bytes: totalBytes,
                    checksum: chunkChecksum,
                });
                manifest.chunkChecksums[index] = chunkChecksum;
                combinedChecksum = combineChunkChecksum(combinedChecksum, chunkChecksum);
                manifest.totalChecksum = combinedChecksum;
                storedBytes += bucket.byteLength;
                storedChunkCount += 1;
                nextIndex += 1;
            } catch (error) {
                await fail(error);
            }
        }

        async function push(bytes) {
            if (failed || plan.length === 0) {
                return getState();
            }
            if (!bytes || bytes.byteLength === 0) {
                return getState();
            }
            pending.push(bytes);
            pendingBytes += bytes.byteLength;
            while (
                !failed &&
                nextIndex < plan.length &&
                pendingBytes >= plan[nextIndex].length
            ) {
                var needed = plan[nextIndex].length;
                var bucket = takeBucket(needed);
                await commitBucket(bucket, nextIndex);
                bucket = null;
            }
            if (pendingBytes === 0) {
                pending = [];
            }
            if (failed) {
                pending = [];
                pendingBytes = 0;
            }
            return getState();
        }

        async function finish() {
            if (finalized) {
                return getState();
            }
            finalized = true;
            if (!failed && plan.length > 0) {
                if (nextIndex < plan.length && pendingBytes > 0) {
                    var needed = plan[nextIndex].length;
                    if (pendingBytes !== needed) {
                        await fail(
                            namedError(
                                "IDBIncompleteError",
                                "expected " +
                                    needed +
                                    " bytes for final chunk, got " +
                                    pendingBytes
                            )
                        );
                    } else {
                        var bucket = takeBucket(needed);
                        await commitBucket(bucket, nextIndex);
                        bucket = null;
                    }
                }
                if (
                    !failed &&
                    (nextIndex !== plan.length || storedBytes !== totalBytes)
                ) {
                    await fail(
                        namedError(
                            "IDBIncompleteError",
                            "stored " + storedBytes + " of " + totalBytes + " bytes"
                        )
                    );
                }
                if (!failed && db) {
                    try {
                        manifest.totalChecksum = combinedChecksum;
                        await putEntry(db, IDB_META_STORE, {
                            id: IDB_MANIFEST_ID,
                            manifest: manifest,
                        });
                        manifestStored = true;
                    } catch (error) {
                        await fail(error);
                    }
                }
            }
            pending = [];
            pendingBytes = 0;
            if (db) {
                var closing = db;
                db = null;
                try {
                    closing.close();
                } catch (ignored) {}
            }
            var state = getState();
            report(state);
            return state;
        }

        async function abort(reason) {
            if (finalized) {
                return getState();
            }
            finalized = true;
            pending = [];
            pendingBytes = 0;
            if (!failed) {
                failed = true;
                failureName = reason || "AbortedError";
                storedAtFailure = storedBytes;
            }
            if (db) {
                var closing = db;
                db = null;
                try {
                    await clearStores(closing);
                } catch (ignored) {}
                try {
                    closing.close();
                } catch (ignored2) {}
            }
            var state = {
                status: "partial",
                reason: "download aborted",
                storedChunkCount: storedChunkCount,
                storedBytes: storedAtFailure,
                wiped: true,
            };
            report(state);
            return state;
        }

        return {
            manifest: manifest,
            start: start,
            push: push,
            finish: finish,
            abort: abort,
            getState: getState,
        };
    }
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
        var lastPercent = -1;
        try {
            while (true) {
                var result = await reader.read();
                if (result.done) {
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
                    if (percent !== lastPercent) {
                        lastPercent = percent;
                        callbacks.onProgress(offset, expectedBytes);
                    }
                }
                if (callbacks && callbacks.onChunk) {
                    await callbacks.onChunk(chunk);
                }
                chunk = null;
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
        return ptr;
    }

    function readFileSlice(file, start, end) {
        return new Promise(function (resolve, reject) {
            var reader = new FileReader();
            reader.onload = function () {
                resolve(new Uint8Array(reader.result));
            };
            reader.onerror = function () {
                reject(reader.error || new Error("File read failed"));
            };
            reader.onabort = function () {
                reject(new Error("File read aborted"));
            };
            reader.readAsArrayBuffer(file.slice(start, end));
        });
    }

    async function loadWeightsFromFile(file, api, expectedBytes, callbacks) {
        assert(file, "file missing");
        assert(api && api.memory && api.memory.buffer, "Wasm API/memory missing");
        assert(expectedBytes > 0, "expectedBytes must be positive");
        assert(
            file.size === expectedBytes,
            "file size mismatch: expected " + expectedBytes + ", got " + file.size
        );
        var ptr = api.pocket_get_weights_buf(expectedBytes) >>> 0;
        if (ptr === 0) {
            throw new Error("pocket_get_weights_buf rejected size " + expectedBytes);
        }
        assert(ptr + expectedBytes <= api.memory.buffer.byteLength, "weights buffer exceeds memory");
        var target = new Uint8Array(api.memory.buffer, ptr, expectedBytes);
        var offset = 0;
        while (offset < expectedBytes) {
            var end = Math.min(offset + IDB_CHUNK_SIZE, expectedBytes);
            var bytes = await readFileSlice(file, offset, end);
            if (bytes.byteLength !== end - offset) {
                throw new Error("File read returned wrong size at offset " + offset);
            }
            target.set(bytes, offset);
            offset += bytes.byteLength;
            if (callbacks && callbacks.onChunk) {
                await callbacks.onChunk(bytes);
            }
            bytes = null;
            if (callbacks && callbacks.onProgress) {
                callbacks.onProgress(offset, expectedBytes);
            }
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
        navigator.serviceWorker
            .register("./sw.js")
            .then(function (registration) {
                if (registration && typeof registration.update === "function") {
                    var update = registration.update();
                    if (update && typeof update.catch === "function") {
                        update.catch(function (error) {
                            if (typeof console !== "undefined" && console.warn) {
                                console.warn("POCKET service worker update failed:", error);
                            }
                        });
                    }
                }
                return registration;
            })
            .catch(function (error) {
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
        var storageStatusEl = document.getElementById("storage-status");
        var downloadButton = document.getElementById("download-model-button");
        var clearButton = document.getElementById("clear-button");
        var fileInput = document.getElementById("file-input");
        var appVersionEl = document.getElementById("app-version");
        var loadDiagnosticEl = document.getElementById("load-diagnostic");
        var reloadAppButton = document.getElementById("reload-app-button");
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

        function showMessage(message) {
            statusEl.hidden = false;
            statusText.textContent = message;
            thinkingDots.hidden = true;
            statusProgress.textContent = "";
        }

        function showError(message) {
            showMessage(message);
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
            if (downloadButton) {
                if (busy) {
                    downloadButton.setAttribute("aria-disabled", "true");
                } else {
                    downloadButton.removeAttribute("aria-disabled");
                }
                downloadButton.disabled = busy;
            }
            if (clearButton) {
                clearButton.disabled = busy;
            }
            if (fileInput) {
                fileInput.disabled = busy;
            }
            if (reloadAppButton) {
                reloadAppButton.disabled = busy;
            }
        }

        function renderStorageStatus(state) {
            if (storageStatusEl) {
                storageStatusEl.textContent = formatStorageStatus(state);
            }
        }

        async function refreshStorageStatus() {
            renderStorageStatus({ status: "checking" });
            try {
                var state = await idbCheckWeights(WEIGHT_BYTES_FALLBACK);
                renderStorageStatus(state);
            } catch (error) {
                renderStorageStatus({ status: "error", errorName: errorNameOf(error) });
            }
        }

        function renderLoadDiagnostic(text) {
            if (loadDiagnosticEl) {
                loadDiagnosticEl.textContent = text || "";
            }
        }

        function refreshRuntimeInfo() {
            if (!appVersionEl) {
                return;
            }
            var origin = window.location.protocol + "//" + window.location.host;
            var isLocalHost =
                window.location.hostname === "localhost" ||
                window.location.hostname === "127.0.0.1";
            var secure = window.location.protocol === "https:" || isLocalHost;
            var base =
                "Build " + APP_VERSION + " / " + SHELL_CACHE_NAME + " · " + origin;
            if (!secure) {
                appVersionEl.textContent = base + " · SW disabled (need HTTPS)";
                return;
            }
            if (typeof navigator === "undefined" || !("serviceWorker" in navigator)) {
                appVersionEl.textContent = base + " · SW unsupported";
                return;
            }
            var controller = navigator.serviceWorker.controller
                ? "controlled"
                : "not controlled";
            var fallback = base + " · SW " + controller;
            appVersionEl.textContent = base + " · SW checking";

            function showCacheInfo(prefix) {
                if (typeof caches === "undefined" || typeof caches.keys !== "function") {
                    appVersionEl.textContent = prefix;
                    return;
                }
                caches.keys().then(
                    function (keys) {
                        if (!keys || keys.length === 0) {
                            appVersionEl.textContent = prefix + " · caches none";
                        } else {
                            appVersionEl.textContent = prefix + " · caches " + keys.join(",");
                        }
                    },
                    function () {
                        appVersionEl.textContent = prefix;
                    }
                );
            }

            if (typeof navigator.serviceWorker.getRegistration === "function") {
                navigator.serviceWorker.getRegistration().then(
                    function (registration) {
                        if (!registration) {
                            showCacheInfo(base + " · SW none");
                            return;
                        }
                        var state = registration.active
                            ? "active"
                            : registration.installing
                            ? "installing"
                            : registration.waiting
                            ? "waiting"
                            : "registered";
                        showCacheInfo(base + " · SW " + state + " (" + controller + ")");
                    },
                    function () {
                        showCacheInfo(fallback);
                    }
                );
            } else {
                showCacheInfo(fallback);
            }
        }

        function clearLoadedState() {
            loaded = false;
            wasmApi = null;
            tokenizer = null;
            eosId = EOS_TOKEN_ID;
        }

        function showLoadDiagnostic(path, ptr, memoryBuffer, byteLength) {
            renderLoadDiagnostic(formatLoadDiagnostic(path, ptr, memoryBuffer, byteLength));
        }

        async function loadModel(options) {
            options = options || {};
            loading = true;
            cancelled = false;
            updateControls();
            showThinking(0);
            var lastStorage = { status: "checking" };
            function setStorage(state) {
                lastStorage = state;
                renderStorageStatus(state);
            }
            setStorage({ status: "checking" });
            renderLoadDiagnostic("");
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
                    throw new Error("pocket_get_weights_buf rejected size " + weightBytes);
                }
                assert(
                    ptr + weightBytes <= candidate.memory.buffer.byteLength,
                    "weights buffer exceeds memory"
                );

                var lastPercent = -1;
                function onWeightProgress(done, total) {
                    var percent = Math.floor((done / total) * 100);
                    if (percent !== lastPercent) {
                        lastPercent = percent;
                        showThinking(percent);
                    }
                }
                function makeWriter() {
                    return createWeightWriter(weightBytes, IDB_CHUNK_SIZE, {
                        onState: setStorage,
                    });
                }
                var storedLocally = false;
                var loadPath = null;

                if (options.file) {
                    if (options.file.size !== weightBytes) {
                        throw new Error(
                            "file size mismatch: expected " +
                                weightBytes +
                                ", got " +
                                options.file.size
                        );
                    }
                    // Files is the source of truth. Load straight into Wasm
                    // memory without copying 103.7 MB into IndexedDB, keeping
                    // the evictable browser vault tiny (shell cache only).
                    await loadWeightsFromFile(options.file, candidate, weightBytes, {
                        onProgress: onWeightProgress,
                    });
                    setStorage({
                        status: "file",
                        totalBytes: weightBytes,
                        chunkCount: Math.ceil(weightBytes / IDB_CHUNK_SIZE),
                    });
                    loadPath = "file";
                } else {
                    if (!options.resync) {
                        try {
                            var loadState = await idbLoadWeightsInto(
                                candidate.memory.buffer,
                                ptr,
                                weightBytes,
                                { onProgress: onWeightProgress }
                            );
                            setStorage(loadState);
                            if (loadState.status === "local") {
                                storedLocally = true;
                                loadPath = "idb";
                            }
                        } catch (checkError) {
                            setStorage({
                                status: "error",
                                errorName: errorNameOf(checkError),
                            });
                        }
                    }
                    if (!storedLocally) {
                        var weightsResponse = await fetchFn("./model/pocket.bin");
                        if (!weightsResponse.ok) {
                            throw new Error("pocket.bin HTTP " + weightsResponse.status);
                        }
                        var networkWriter = makeWriter();
                        await networkWriter.start();
                        try {
                            await loadWeightsFromResponse(
                                weightsResponse,
                                candidate,
                                weightBytes,
                                {
                                    onProgress: onWeightProgress,
                                    onChunk: function (chunk) {
                                        return networkWriter.push(chunk);
                                    },
                                }
                            );
                        } catch (streamError) {
                            await networkWriter.abort(errorNameOf(streamError));
                            throw streamError;
                        }
                        var networkState = await networkWriter.finish();
                        setStorage(networkState);
                        storedLocally = networkState.status === "local";
                        loadPath = "net";
                    }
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
                if (loadPath) {
                    showLoadDiagnostic(loadPath, ptr, candidate.memory.buffer, weightBytes);
                }
                clearStatus();
                return true;
            } catch (error) {
                clearLoadedState();
                renderLoadDiagnostic("");
                if (lastStorage.status === "checking") {
                    setStorage({
                        status: "error",
                        errorName: isNetworkError(error) ? "offline" : errorNameOf(error),
                    });
                }
                if (isNetworkError(error)) {
                    showError("Offline — connect to LAN to stream pocket.bin.");
                } else {
                    showError("Load failed: " + errorMessage(error));
                }
                return false;
            } finally {
                loading = false;
                updateControls();
            }
        }

        async function resyncWeightsOnly() {
            if (!wasmApi) {
                clearLoadedState();
                return loadModel({ resync: true });
            }
            loading = true;
            cancelled = false;
            updateControls();
            showThinking(0);
            renderLoadDiagnostic("");
            var lastStorage = { status: "checking" };
            function setStorage(state) {
                lastStorage = state;
                renderStorageStatus(state);
            }
            setStorage({ status: "checking" });
            try {
                var configResponse = await fetchFn("./model/config.json");
                if (!configResponse.ok) {
                    throw new Error("config.json HTTP " + configResponse.status);
                }
                var config = await configResponse.json();
                var weightBytes =
                    config && config.weights && typeof config.weights.total_bytes === "number"
                        ? config.weights.total_bytes
                        : WEIGHT_BYTES_FALLBACK;
                var weightsResponse = await fetchFn("./model/pocket.bin");
                if (!weightsResponse.ok) {
                    throw new Error("pocket.bin HTTP " + weightsResponse.status);
                }
                var contentLength = readContentLength(weightsResponse);
                if (contentLength !== null && contentLength !== weightBytes) {
                    throw new Error(
                        "Content-Length mismatch: expected " +
                            weightBytes +
                            ", got " +
                            contentLength
                    );
                }
                var liveApi = wasmApi;
                var ptr = liveApi.pocket_get_weights_buf(weightBytes) >>> 0;
                if (ptr === 0) {
                    throw new Error("pocket_get_weights_buf rejected size " + weightBytes);
                }
                assert(
                    ptr + weightBytes <= liveApi.memory.buffer.byteLength,
                    "weights buffer exceeds memory"
                );
                var writer = createWeightWriter(weightBytes, IDB_CHUNK_SIZE, {
                    onState: setStorage,
                });
                await writer.start();
                var lastPercent = -1;
                try {
                    await loadWeightsFromResponse(weightsResponse, liveApi, weightBytes, {
                        onProgress: function (done, total) {
                            var percent = Math.floor((done / total) * 100);
                            if (percent !== lastPercent) {
                                lastPercent = percent;
                                showThinking(percent);
                            }
                        },
                        onChunk: function (chunk) {
                            return writer.push(chunk);
                        },
                    });
                } catch (streamError) {
                    await writer.abort(errorNameOf(streamError));
                    // The live Wasm weight buffer was partially overwritten.
                    clearLoadedState();
                    throw streamError;
                }
                var state = await writer.finish();
                setStorage(state);
                var initRc = liveApi.pocket_init(MAX_SEQ_LEN);
                if (initRc !== 0) {
                    clearLoadedState();
                    throw new Error(
                        "pocket_init(" + MAX_SEQ_LEN + ") failed with code " + initRc
                    );
                }
                loaded = true;
                showLoadDiagnostic("net", ptr, liveApi.memory.buffer, weightBytes);
                clearStatus();
            } catch (error) {
                if (lastStorage.status === "checking") {
                    setStorage({
                        status: "error",
                        errorName: isNetworkError(error) ? "offline" : errorNameOf(error),
                    });
                }
                if (isNetworkError(error)) {
                    showError("Offline — connect to LAN to stream pocket.bin.");
                } else {
                    showError("Re-sync failed: " + errorMessage(error));
                }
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
        if (downloadButton) {
            downloadButton.addEventListener("click", function (event) {
                if (loading || generating) {
                    if (event && event.preventDefault) {
                        event.preventDefault();
                    }
                    return;
                }
                showMessage(
                    "Downloading pocket.bin — save it in Files, then tap Load from file."
                );
            });
        }
        if (clearButton) {
            clearButton.addEventListener("click", function () {
                if (loading || generating) {
                    return;
                }
                loading = true;
                updateControls();
                renderLoadDiagnostic("");
                function finishClear() {
                    clearLoadedState();
                    loading = false;
                    updateControls();
                }
                idbWipeWeights().then(
                    function () {
                        finishClear();
                        renderStorageStatus({ status: "missing" });
                        clearStatus();
                    },
                    function (error) {
                        finishClear();
                        renderStorageStatus({
                            status: "error",
                            errorName: errorNameOf(error),
                        });
                    }
                );
            });
        }
        if (reloadAppButton) {
            reloadAppButton.addEventListener("click", function () {
                if (loading || generating) {
                    return;
                }
                reloadAppButton.disabled = true;
                function reloadNow() {
                    try {
                        window.location.reload();
                    } catch (ignored) {}
                }
                if (
                    typeof navigator !== "undefined" &&
                    navigator.serviceWorker &&
                    typeof navigator.serviceWorker.getRegistration === "function"
                ) {
                    navigator.serviceWorker
                        .getRegistration()
                        .then(function (registration) {
                            if (registration && typeof registration.update === "function") {
                                return registration.update().then(
                                    function () {
                                        return new Promise(function (resolve) {
                                            setTimeout(resolve, 300);
                                        });
                                    },
                                    function () {
                                        return null;
                                    }
                                );
                            }
                            return null;
                        })
                        .then(reloadNow, reloadNow);
                } else {
                    reloadNow();
                }
            });
        }
        if (fileInput) {
            fileInput.addEventListener("change", function () {
                var file = fileInput.files && fileInput.files[0];
                try {
                    fileInput.value = "";
                } catch (ignored) {}
                if (!file || loading || generating) {
                    return;
                }
                loadModel({ file: file });
            });
        }

        function requestPersistentStorage() {
            if (
                typeof navigator !== "undefined" &&
                navigator.storage &&
                typeof navigator.storage.persist === "function"
            ) {
                try {
                    var persisted = navigator.storage.persist();
                    if (persisted && typeof persisted.catch === "function") {
                        persisted.catch(function () {});
                    }
                } catch (ignored) {}
            }
        }

        clearStatus();
        updateControls();
        refreshRuntimeInfo();
        registerServiceWorker();
        requestPersistentStorage();
        setTimeout(refreshRuntimeInfo, 1500);
        refreshStorageStatus();
    }

    var api = {
        MAX_SEQ_LEN: MAX_SEQ_LEN,
        DEFAULT_VOCAB_SIZE: DEFAULT_VOCAB_SIZE,
        EOS_TOKEN_ID: EOS_TOKEN_ID,
        SYSTEM_PROMPT: SYSTEM_PROMPT,
        DEFAULT_MAX_NEW_TOKENS: DEFAULT_MAX_NEW_TOKENS,
        IDB_CHUNK_SIZE: IDB_CHUNK_SIZE,
        WEIGHT_BYTES_FALLBACK: WEIGHT_BYTES_FALLBACK,
        APP_VERSION: APP_VERSION,
        SHELL_CACHE_NAME: SHELL_CACHE_NAME,
        FNV_OFFSET: FNV_OFFSET,
        weightChecksum: weightChecksum,
        combineChunkChecksum: combineChunkChecksum,
        formatLoadDiagnostic: formatLoadDiagnostic,
        maxNewTokensForPrompt: maxNewTokensForPrompt,
        createTokenizer: createTokenizer,
        buildChatMLPrompt: buildChatMLPrompt,
        planWeightChunks: planWeightChunks,
        buildWeightManifest: buildWeightManifest,
        validateStoredManifest: validateStoredManifest,
        formatStorageStatus: formatStorageStatus,
        formatMegabytes: formatMegabytes,
        createWeightWriter: createWeightWriter,
        idbCheckWeights: idbCheckWeights,
        idbHasWeights: idbHasWeights,
        idbLoadWeightsInto: idbLoadWeightsInto,
        idbWipeWeights: idbWipeWeights,
        loadWeightsFromResponse: loadWeightsFromResponse,
        loadWeightsFromFile: loadWeightsFromFile,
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
