import assert from "node:assert/strict";
import test from "node:test";

import worker from "./worker.mjs";

const env = { APP_ORIGIN: "https://cultivision.onrender.com" };
const publicUrl = "https://cultivision.example";
const forecastUrl = `${publicUrl}/_providers/open-meteo/forecast`;

test("forwards the request body and query to the configured application host", async (t) => {
  t.mock.method(globalThis, "fetch", async (request, options) => {
    assert.equal(request.url, "https://cultivision.onrender.com//pest?mode=field");
    assert.equal(request.method, "POST");
    assert.equal(request.headers.get("Content-Type"), "application/x-www-form-urlencoded");
    assert.equal(await request.text(), "crop=rice");
    assert.equal(options.redirect, "manual");
    return new Response("response");
  });
  const response = await worker.fetch(new Request(`${publicUrl}//pest?mode=field`, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: "crop=rice",
  }), env);
  assert.equal(await response.text(), "response");
});

test("keeps application redirects on the public hostname", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response(null, {
    status: 303,
    headers: { Location: "/weather?q=Pune" },
  }));
  const response = await worker.fetch(new Request(publicUrl), env);
  assert.equal(response.status, 303);
  assert.equal(response.headers.get("Location"), `${publicUrl}/weather?q=Pune`);
});

test("does not rewrite redirects to external sites", async (t) => {
  t.mock.method(globalThis, "fetch", async () => Response.redirect("https://open-meteo.com/"));
  const response = await worker.fetch(new Request(publicUrl), env);
  assert.equal(response.headers.get("Location"), "https://open-meteo.com/");
});

test("returns a brief service error if the application connection fails", async (t) => {
  t.mock.method(globalThis, "fetch", async () => { throw new Error("Upstream unavailable"); });
  const response = await worker.fetch(new Request(publicUrl), env);
  assert.equal(response.status, 502);
  assert.equal(response.headers.get("Cache-Control"), "no-store");
});

test("requests only the seven-day forecast from Open-Meteo and caches successful responses", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url.origin, "https://api.open-meteo.com");
    assert.equal(url.pathname, "/v1/forecast");
    assert.equal(url.searchParams.get("latitude"), "19.9973");
    assert.equal(url.searchParams.get("longitude"), "73.7910");
    assert.equal(url.searchParams.get("forecast_days"), "7");
    assert.equal(url.searchParams.get("timezone"), "auto");
    assert.equal(url.searchParams.get("daily").split(",").length, 6);
    assert.equal(options.cf.cacheTtlByStatus["200-299"], 900);
    assert.equal(options.redirect, "manual");
    return Response.json({ timezone: "Asia/Kolkata" });
  });
  const response = await worker.fetch(new Request(`${forecastUrl}?latitude=19.99727&longitude=73.791&forecast_days=14`), env);
  assert.deepEqual(await response.json(), { timezone: "Asia/Kolkata" });
});

test("never passes provider redirects to the caller", async (t) => {
  t.mock.method(globalThis, "fetch", async () => Response.redirect("https://open-meteo.com/"));
  const response = await worker.fetch(new Request(`${forecastUrl}?latitude=19.99&longitude=73.79`), env);
  assert.equal(response.status, 503);
  assert.equal(response.headers.get("Location"), null);
});

test("rejects invalid relay requests before reaching Open-Meteo or Render", async (t) => {
  const fetchMock = t.mock.method(globalThis, "fetch", async () => new Response());
  for (const query of ["longitude=73", "latitude=90.1&longitude=73", "latitude=1&longitude=NaN"]) {
    assert.equal((await worker.fetch(new Request(`${forecastUrl}?${query}`), env)).status, 400);
  }
  assert.equal((await worker.fetch(new Request(forecastUrl, { method: "POST" }), env)).status, 405);
  assert.equal(fetchMock.mock.callCount(), 0);
});
