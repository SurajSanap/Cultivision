(() => {
  "use strict";

  for (const group of document.querySelectorAll("[data-number-suggestions]")) {
    const buttons = Array.from(group.querySelectorAll("button"));
    const input = document.getElementById(buttons[0].dataset.setNumber);
    group.hidden = false;

    function updateSelection() {
      for (const button of buttons) {
        const selected = input.value !== "" && input.valueAsNumber === Number(button.value);
        button.setAttribute("aria-pressed", selected.toString());
      }
    }

    input.addEventListener("input", updateSelection);
    input.addEventListener("change", updateSelection);
    group.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-set-number]");
      if (!button) return;
      input.value = button.value;
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
  }

  function connectPlaceSearch(form) {
    const input = form.elements.q;
    const scope = form.elements.scope;
    const list = form.querySelector(".place-suggestions");
    const status = form.querySelector("[data-place-status]");
    let links = [];
    let active = -1;
    let pending;
    let timer;

    input.setAttribute("role", "combobox");
    input.setAttribute("aria-autocomplete", "list");
    input.setAttribute("aria-controls", list.id);
    input.setAttribute("aria-expanded", "false");

    function close() {
      clearTimeout(timer);
      pending?.abort();
      list.hidden = true;
      input.setAttribute("aria-expanded", "false");
      input.removeAttribute("aria-activedescendant");
      active = -1;
    }

    async function search() {
      const request = new AbortController();
      pending = request;
      const params = new URLSearchParams({ q: input.value.trim() });
      if (scope?.checked) params.set("scope", "world");

      try {
        const response = await fetch(`${form.dataset.placeSearch}?${params}`, { signal: request.signal });
        if (!response.ok) throw new Error("Place lookup failed");
        const places = await response.json();
        if (request.signal.aborted) return;
        const items = places.map((place, number) => {
          const item = document.createElement("li");
          item.role = "presentation";
          const link = document.createElement("a");
          link.id = `${list.id}-${number}`;
          link.href = place.url;
          link.textContent = place.label;
          link.role = "option";
          link.tabIndex = -1;
          link.setAttribute("aria-selected", "false");
          item.append(link);
          return item;
        });
        list.replaceChildren(...items);
        links = Array.from(list.querySelectorAll("a"));
        list.hidden = links.length === 0;
        input.setAttribute("aria-expanded", (!list.hidden).toString());
        status.textContent = links.length
          ? `${links.length} matching places. Use the arrow keys to choose.`
          : "No suggestions for this search.";
      } catch (error) {
        if (error.name !== "AbortError") status.textContent = "Live suggestions are unavailable. You can still submit your search.";
      }
    }

    function queueSearch() {
      close();
      status.textContent = "";
      if (input.value.trim().length >= 2) timer = setTimeout(search, 300);
    }

    input.addEventListener("input", queueSearch);
    input.addEventListener("focus", () => {
      if (input.value) queueSearch();
    });
    input.addEventListener("blur", close);
    scope?.addEventListener("change", () => {
      if (input.value.trim().length < 2) return;
      input.focus();
      queueSearch();
    });
    list.addEventListener("pointerdown", (event) => event.preventDefault());
    input.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        if (!list.hidden) event.preventDefault();
        close();
        return;
      }
      if (list.hidden) return;
      if (event.key === "Enter" && active >= 0) {
        event.preventDefault();
        links[active].click();
      }
      if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
      event.preventDefault();
      active = event.key === "ArrowDown"
        ? (active + 1) % links.length
        : (active > 0 ? active - 1 : links.length - 1);
      links.forEach((link, index) => link.setAttribute("aria-selected", (index === active).toString()));
      input.setAttribute("aria-activedescendant", links[active].id);
      links[active].scrollIntoView({ block: "nearest" });
    });
  }

  function connectLocation(action) {
    const button = action.querySelector("[data-locate]");
    const status = action.querySelector("[data-location-status]");
    const form = action.closest("form");
    action.hidden = false;
    if (!window.isSecureContext || !navigator.geolocation) {
      button.disabled = true;
      status.textContent = "Location is unavailable here. Search by town or PIN code.";
      return;
    }

    function locate(automatic = false) {
      button.disabled = true;
      status.textContent = "Checking your location…";
      navigator.geolocation.getCurrentPosition(
        ({ coords }) => {
          if (automatic && form.elements.q.value.trim()) {
            button.disabled = false;
            status.textContent = "";
            return;
          }
          const url = new URL(form.action);
          url.searchParams.set("lat", coords.latitude.toFixed(3));
          url.searchParams.set("lon", coords.longitude.toFixed(3));
          url.searchParams.set("place", "Near your location");
          window.location.assign(url.href);
        },
        ({ code }) => {
          button.disabled = false;
          status.textContent = code === 1
            ? "Location permission is unavailable. Search by town or PIN code."
            : "We couldn’t get your location. Try again or search by town or PIN code.";
        },
        { enableHighAccuracy: false, timeout: 8000, maximumAge: 300000 },
      );
    }

    button.addEventListener("click", () => locate());
    if (!button.hasAttribute("data-auto-location")) return;
    const key = "cultivision.location-attempted";
    try {
      if (sessionStorage.getItem(key)) return;
      sessionStorage.setItem(key, "true");
    } catch {
      // Coordinates in the resulting URL still prevent another automatic lookup.
    }
    locate(true);
  }

  for (const form of document.querySelectorAll("[data-place-search]")) connectPlaceSearch(form);
  for (const action of document.querySelectorAll("[data-location-action]")) connectLocation(action);
  const print = document.querySelector("[data-print-result]");
  if (print) {
    print.hidden = false;
    const expanded = new Set();
    window.addEventListener("beforeprint", () => {
      for (const detail of document.querySelectorAll(".crop-shortlist details:not([open])")) {
        expanded.add(detail);
        detail.open = true;
      }
    });
    window.addEventListener("afterprint", () => {
      for (const detail of expanded) detail.open = false;
      expanded.clear();
    });
    print.addEventListener("click", () => window.print());
  }
})();
