"use strict";

var CACHE_NAME = "pocket-shell-v2";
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
        caches
            .open(CACHE_NAME)
            .then(function (cache) {
                return Promise.all(
                    SHELL_FILES.map(function (url) {
                        return cache
                            .add(new Request(url))
                            .catch(function (error) {
                                console.warn(
                                    "POCKET SW: could not cache " + url + ": " + error
                                );
                                return Promise.resolve(false);
                            });
                    })
                );
            })
            .then(function () {
                return self.skipWaiting();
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
    event.respondWith(
        caches
            .match(event.request)
            .then(function (cached) {
                if (cached) {
                    return cached;
                }
                return fetch(event.request);
            })
            .catch(function () {
                /* Network failed and no cache entry. For shell navigation
                   requests, return the cached index.html so the standalone
                   app still opens offline with a clear status message. */
                if (
                    event.request.mode === "navigate" ||
                    url.pathname === "/" ||
                    url.pathname.slice(-11) === "index.html"
                ) {
                    return caches.match("./index.html");
                }
                throw new Error("offline");
            })
    );
});
