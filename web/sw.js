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
                return cache.addAll(SHELL_FILES);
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
    // The ~103 MiB weight blob is intentionally not precached or cached here.
    // Offline weight persistence is a separate HTTPS/iOS quota test.
    if (url.pathname.slice(-10) === "pocket.bin") {
        return;
    }
    event.respondWith(
        caches.match(event.request).then(function (cached) {
            if (cached) {
                return cached;
            }
            return fetch(event.request);
        })
    );
});
