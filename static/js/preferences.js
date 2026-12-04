(() => {
  "use strict";

  const storageKey = "cultivision.preferences";
  const themes = ["system", "light", "dark", "harvest"];
  const root = document.documentElement;
  let saved;
  try {
    saved = JSON.parse(localStorage.getItem(storageKey));
  } catch {
    saved = null;
  }
  const preferences = {
    theme: themes.includes(saved?.theme) ? saved.theme : "system",
    motionReduced: saved?.motionReduced === true,
    sound: saved?.sound === true,
  };

  function applyPreferences() {
    if (preferences.theme === "system") {
      delete root.dataset.theme;
    } else {
      root.dataset.theme = preferences.theme;
    }
    root.toggleAttribute("data-reduce-motion", preferences.motionReduced);
  }

  function savePreferences() {
    applyPreferences();
    try {
      localStorage.setItem(storageKey, JSON.stringify(preferences));
    } catch {
      // The current page still honors the selection when storage is unavailable.
    }
  }

  let audioContext;
  let nextSoundTime = 0;

  async function playSound(kind = "tap") {
    if (!preferences.sound || !window.AudioContext) return false;
    try {
      audioContext ??= new AudioContext();
      if (audioContext.state === "suspended") await audioContext.resume();
      if (!preferences.sound || audioContext.state !== "running") return false;

      const now = audioContext.currentTime;
      if (now < nextSoundTime) return true;
      const frequencies = kind === "confirm" ? [523.25, 659.25, 783.99] : [659.25, 783.99];
      const duration = kind === "confirm" ? .13 : .075;
      frequencies.forEach((frequency, index) => {
        const start = now + index * duration * .62;
        const oscillator = audioContext.createOscillator();
        const envelope = audioContext.createGain();
        oscillator.type = "sine";
        oscillator.frequency.value = frequency;
        envelope.gain.setValueAtTime(0, start);
        envelope.gain.linearRampToValueAtTime(.055, start + .015);
        envelope.gain.exponentialRampToValueAtTime(.001, start + duration);
        oscillator.connect(envelope).connect(audioContext.destination);
        oscillator.start(start);
        oscillator.stop(start + duration);
      });
      nextSoundTime = now + duration * 2;
      return true;
    } catch {
      return false;
    }
  }

  function connectPreferences() {
    const trigger = document.querySelector("[data-preferences]");
    const dialog = document.querySelector("#preferences");
    if (!trigger || typeof dialog?.showModal !== "function") return;

    const motion = dialog.querySelector("#reduce-motion");
    const sound = dialog.querySelector("#sound-effects");
    const preview = dialog.querySelector("[data-sound-preview]");
    const status = dialog.querySelector("[data-settings-status]");
    dialog.querySelector(`input[value="${preferences.theme}"]`).checked = true;
    motion.checked = preferences.motionReduced;
    sound.checked = preferences.sound;
    preview.disabled = !preferences.sound;
    trigger.hidden = false;

    trigger.addEventListener("click", () => dialog.showModal());
    dialog.addEventListener("change", (event) => {
      const control = event.target;
      if (control.name === "theme") {
        preferences.theme = control.value;
      } else if (control === motion) {
        preferences.motionReduced = motion.checked;
      } else if (control === sound) {
        preferences.sound = sound.checked;
        preview.disabled = !preferences.sound;
        status.textContent = preferences.sound ? "Sound effects on." : "Sound effects off.";
      } else {
        return;
      }
      savePreferences();
      void playSound(control === sound ? "confirm" : "tap");
    });
    preview.addEventListener("click", async () => {
      const played = await playSound("confirm");
      status.textContent = played ? "Sound preview played." : "Sound is currently unavailable.";
    });
  }

  function connectExample() {
    const button = document.querySelector("[data-crop-example]");
    if (!button) return;
    const fields = button.form.querySelectorAll("[data-sample]");
    button.hidden = false;
    button.addEventListener("click", () => {
      for (const field of fields) {
        field.value = field.dataset.sample;
        field.dispatchEvent(new Event("input", { bubbles: true }));
      }
      fields[0].focus();
      button.form.querySelector("[data-example-status]").textContent = "Sample field values loaded. You can edit any value.";
      void playSound("confirm");
    });
  }

  function connectPhoto() {
    const dropZone = document.querySelector("[data-photo-drop]");
    if (!dropZone) return;
    const input = dropZone.querySelector("input");
    const preview = dropZone.querySelector("img");
    const status = dropZone.querySelector("[data-photo-status]");
    let objectUrl;

    function showPhoto() {
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      preview.hidden = true;
      preview.removeAttribute("src");
      input.setCustomValidity("");
      const file = input.files[0];
      status.textContent = "";
      if (!file) return;
      if (file.size >= 16 * 1024 * 1024) {
        const message = "Choose a photo smaller than 16 MB.";
        input.setCustomValidity(message);
        status.textContent = message;
        return;
      }
      status.textContent = `Selected ${file.name}`;
      if (["image/png", "image/jpeg", "image/gif"].includes(file.type)) {
        objectUrl = URL.createObjectURL(file);
        preview.src = objectUrl;
      }
      void playSound("confirm");
    }

    preview.addEventListener("load", () => { preview.hidden = false; });
    input.addEventListener("change", showPhoto);

    if (!window.DataTransfer) return;
    dropZone.querySelector("[data-drop-help]").hidden = false;
    dropZone.addEventListener("dragover", (event) => {
      if (!event.dataTransfer.types.includes("Files")) return;
      event.preventDefault();
      dropZone.toggleAttribute("data-dragging", true);
    });
    dropZone.addEventListener("dragleave", (event) => {
      if (!dropZone.contains(event.relatedTarget)) dropZone.removeAttribute("data-dragging");
    });
    dropZone.addEventListener("drop", (event) => {
      event.preventDefault();
      dropZone.removeAttribute("data-dragging");
      if (event.dataTransfer.files.length !== 1) {
        status.textContent = "Drop one photo at a time.";
        return;
      }
      input.files = event.dataTransfer.files;
      showPhoto();
    });
  }

  applyPreferences();
  document.addEventListener("DOMContentLoaded", () => {
    connectPreferences();
    connectExample();
    connectPhoto();
    document.addEventListener("click", (event) => {
      if (event.target.closest("main summary")) void playSound();
    });
  });
})();
