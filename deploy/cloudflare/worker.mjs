const forecastPath = "/_providers/open-meteo/forecast";
const dailyFields = [
  "temperature_2m_min",
  "temperature_2m_max",
  "precipitation_sum",
  "precipitation_probability_max",
  "wind_gusts_10m_max",
  "et0_fao_evapotranspiration",
];

async function forecast(request, query) {
  if (request.method !== "GET") {
    return new Response(null, { status: 405, headers: { Allow: "GET" } });
  }
  const latitude = query.get("latitude")?.trim();
  const longitude = query.get("longitude")?.trim();
  if (!latitude || !longitude || !(Math.abs(Number(latitude)) <= 90 && Math.abs(Number(longitude)) <= 180)) {
    return Response.json({ error: true }, { status: 400 });
  }

  const upstream = new URL("https://api.open-meteo.com/v1/forecast");
  upstream.search = new URLSearchParams({
    latitude: Number(latitude).toFixed(4),
    longitude: Number(longitude).toFixed(4),
    daily: dailyFields.join(","),
    temperature_unit: "celsius",
    wind_speed_unit: "kmh",
    precipitation_unit: "mm",
    timezone: "auto",
    forecast_days: "7",
  });
  try {
    const response = await fetch(upstream, {
      redirect: "manual",
      cf: { cacheEverything: true, cacheTtlByStatus: { "200-299": 900, "300-599": -1 } },
    });
    if (response.ok) return response;
    return Response.json({ error: true }, { status: 503 });
  } catch {
    return Response.json({ error: true }, { status: 502 });
  }
}

export default {
  async fetch(request, env) {
    const publicUrl = new URL(request.url);
    if (publicUrl.pathname === forecastPath) return forecast(request, publicUrl.searchParams);
    const origin = new URL(env.APP_ORIGIN);
    const upstreamUrl = new URL(publicUrl);
    upstreamUrl.protocol = origin.protocol;
    upstreamUrl.host = origin.host;

    const upstreamRequest = new Request(upstreamUrl, request);
    upstreamRequest.headers.delete("Host");
    let upstream;
    try {
      upstream = await fetch(upstreamRequest, { redirect: "manual" });
    } catch {
      return new Response("Cultivision could not reach its application server. Try again shortly.", {
        status: 502,
        headers: { "Cache-Control": "no-store", "Content-Type": "text/plain; charset=utf-8" },
      });
    }

    const location = upstream.headers.get("Location");
    if (!location) return upstream;
    const redirect = new URL(location, upstreamUrl);
    if (redirect.origin !== origin.origin) return upstream;

    redirect.protocol = publicUrl.protocol;
    redirect.host = publicUrl.host;
    const responseHeaders = new Headers(upstream.headers);
    responseHeaders.set("Location", redirect.href);
    return new Response(upstream.body, {
      status: upstream.status,
      statusText: upstream.statusText,
      headers: responseHeaders,
    });
  },
};
