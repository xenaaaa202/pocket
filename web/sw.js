"use strict";

var CACHE_NAME = "pocket-shell-v7";
var SHELL_FILES = [
    "./",
    "./index.html",
    "./app.js",
    "./manifest.json",
    "./pocket.wasm",
    "./model/config.json",
    "./model/tokenizer.json",
];

self.addEventListener("install", function (event) {
    event.waitUntil(
        // Fetch every shell asset first. If any asset fails or returns a
        // non-2xx response, reject the install so the browser keeps the
        // previous working worker instead of activating a partial shell.
        Promise.all(
            SHELL_FILES.map(function (url) {
                return fetch(new Request(url)).then(function (response) {
                    if (!response || !response.ok) {
                        throw new Error(
                            "HTTP " +
                                (response ? response.status : "error") +
                                " for " +
                                url
                        );
                    }
                    return { url: url, response: response };
                });
            })
        )
            .then(function (entries) {
                return caches
                    .open(CACHE_NAME)
                    .then(function (cache) {
                        return Promise.all(
                            entries.map(function (entry) {
                                return cache.put(
                                    new Request(entry.url),
                                    entry.response
                                );
                            })
                        );
                    });
            })
            .then(function () {
                return self.skipWaiting();
            })
            .catch(function (error) {
                console.warn(
                    "POCKET SW: install aborted; shell incomplete: " + error
                );
                throw error;
            })
    );
});

self.addEventListener("activate", function (event) {
    event.waitUntil(
        caches
            .keys()
            .then(function (keys) {
                return Promise.all(
                    keys.map(function (key) {
                        if (key !== CACHE_NAME) {
                            return caches.delete(key);
                        }
                        return Promise.resolve(false);
                    })
                );
            })
            .then(function () {
                return self.clients.claim();
            })
    );
});

self.addEventListener("message", function (event) {
    if (event.data === "skipWaiting") {
        self.skipWaiting();
    }
});

self.addEventListener("fetch", function (event) {
    if (event.request.method !== "GET") {
        return;
    }
    var url = new URL(event.request.url);
    if (url.origin !== self.location.origin) {
        return;
    }
    // pocket.bin is streamed directly into Wasm memory by app.js; it is NOT
    // cached by the Service Worker. iOS 12.5.8 Cache Storage quota cannot
    // hold the ~103 MiB weight blob, and a partial cache entry would corrupt
    // the content-length check in the loader. When offline, app.js catches
    // the network error and shows a clear status message.
    if (url.pathname.slice(-10) === "pocket.bin") {
        return;
    }
    function cachedFallback() {
        return caches.match(event.request).then(function (cached) {
            if (cached) {
                return cached;
            }
            if (
                event.request.mode === "navigate" ||
                url.pathname === "/" ||
                url.pathname.slice(-11) === "index.html"
            ) {
                return caches.match("./index.html");
            }
            throw new Error("offline");
        });
    }
    // Cache-first so cold offline launches never wait on a dead LAN; refresh
    // the small shell cache from the network in the background when online.
    var networkPromise = fetch(event.request).then(function (response) {
        if (response && response.ok) {
            var copy = response.clone();
            var update = caches
                .open(CACHE_NAME)
                .then(function (cache) {
                    return cache.put(event.request, copy);
                })
                .catch(function () {});
            return update.then(function () {
                return response;
            });
        }
        return response;
    });
    event.waitUntil(networkPromise.catch(function () {}));
    event.respondWith(
        caches.match(event.request).then(function (cached) {
            if (cached) {
                return cached;
            }
            return networkPromise.catch(function () {
                return cachedFallback();
            });
        })
    );
});
