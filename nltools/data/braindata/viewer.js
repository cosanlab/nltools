// niivue viewer for BrainData.iplot(), driven through anywidget's *standard*
// model API (get / set / save_changes / on) only — no host-specific protocol
// (the contrast with ipyniivue, see cosanlab/nltools#455), so the widget works
// identically in Jupyter and `marimo edit`.
//
// niivue comes from a CDN at render time, pinned to keep the API stable. The
// build is a classic script that sets a `niivue` global, hence the script tag;
// the shared promise loads it once per page.
const NIIVUE_URL =
  "https://cdn.jsdelivr.net/npm/@niivue/niivue@1.0.0-rc.378/dist/standalone/niivue.webgl2.iife.js";

globalThis.__nltoolsNiivue ??= new Promise((resolve, reject) => {
  const script = document.createElement("script");
  script.src = NIIVUE_URL;
  script.onload = () => resolve(globalThis.niivue);
  script.onerror = () => {
    globalThis.__nltoolsNiivue = undefined; // so the next render retries
    reject(new Error(`Could not load ${NIIVUE_URL}`));
  };
  document.head.append(script);
});
const { default: NiiVue, SLICE_TYPE } = await globalThis.__nltoolsNiivue;

// A window no voxel reaches, so the volume draws black.
const BLANK_NAME = "blank.nii.gz";
const BLANK_WINDOW = { calMin: 1e37, calMax: 2e37 };

// A traitlets `Bytes` trait arrives in JS as a DataView. niivue loads a File,
// whose extension selects the reader. Empty bytes (an absent optional volume)
// yield `null`.
function bytesToFile(dv, name) {
  if (!dv || dv.byteLength === 0) return null;
  return new File([dv], `${name}.nii.gz`);
}

// niivue treats a NaN calMin/calMax as "auto" (percentile-derived). A null
// trait (window left on auto) maps to NaN; a number passes through.
function orNaN(x) {
  return x === null || x === undefined ? NaN : x;
}

// A trait or slider value that is really a number (a null/undefined trait or a
// NaN parse means "leave this edge alone").
function isNumber(x) {
  return x !== null && x !== undefined && !Number.isNaN(x);
}

function formatValue(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return Number.parseFloat(number.toPrecision(4)).toString();
}

export default {
  async render({ model, el }) {
    el.style.width = "100%";

    // --- DOM: optional threshold controls + the WebGL canvas -------------- //
    let floorInput = null;
    let ceilInput = null;
    let floorValue = null;
    let ceilValue = null;
    const bounds = model.get("slider_bounds") || {};
    // The window is a magnitude window mirrored onto the negative limb, and a
    // floor of zero (or below) admits every zero-valued voxel — the whole
    // volume box outside the mask paints in the negative colormap. Never let
    // the applied floor reach zero, whatever the slider or the model says.
    //
    // The epsilon is the slider's own lower bound, which Python guarantees is
    // strictly positive and at or below the resolved `cal_min`. Deriving it
    // here instead (from the step, say) would let the two drift apart and
    // raise the rendered floor above the window Python resolved.
    const floorEps = Number(bounds.min) > 0 ? Number(bounds.min) : 1e-9;
    const clampFloor = (v) => Math.max(Math.abs(v), floorEps);

    if (model.get("controls")) {
      const controls = document.createElement("div");
      controls.style.cssText =
        "display:flex;gap:0.75rem;align-items:center;font:12px/1.4 system-ui," +
        "sans-serif;padding:4px 2px;flex-wrap:wrap";

      const mkRange = (labelText, value) => {
        const wrap = document.createElement("label");
        wrap.style.cssText =
          "display:flex;gap:0.4rem;align-items:center;flex:1 1 200px";
        const span = document.createElement("span");
        span.textContent = labelText;
        const low = document.createElement("span");
        low.textContent = formatValue(bounds.min ?? 0);
        const high = document.createElement("span");
        high.textContent = formatValue(bounds.max ?? 1);
        const input = document.createElement("input");
        input.type = "range";
        input.min = bounds.min ?? 0;
        input.max = bounds.max ?? 1;
        input.step = bounds.step ?? 0.01;
        input.value = value ?? bounds.min ?? 0;
        input.style.flex = "1";
        const output = document.createElement("output");
        output.textContent = formatValue(input.value);
        output.style.cssText = "min-width:6ch;text-align:right;font-variant-numeric:tabular-nums";
        wrap.append(span, low, input, high, output);
        controls.appendChild(wrap);
        return [input, output];
      };

      [floorInput, floorValue] = mkRange("min", bounds.value_low);
      [ceilInput, ceilValue] = mkRange("max", bounds.value_high);
      el.appendChild(controls);
    }

    const height = model.get("height") || 400;
    // niivue's resize observer sizes the canvas from its *parent* and rewrites
    // the canvas's own inline height to 100%, so the requested height has to
    // live on a wrapper. Without it the viewer collapses to the parent's
    // natural height (~150px) in any host that doesn't size the widget for
    // us — static/exported pages, iframes, plain Jupyter output areas.
    const canvasWrap = document.createElement("div");
    canvasWrap.style.cssText = `width:100%;height:${height}px`;
    const canvas = document.createElement("canvas");
    canvas.style.cssText = "width:100%;height:100%;display:block";
    canvasWrap.appendChild(canvas);
    el.appendChild(canvasWrap);

    // --- niivue instance --------------------------------------------------- //
    const nv = new NiiVue({
      isColorbarVisible: model.get("colorbar"),
      ...(model.get("niivue_opts") || {}),
    });
    await nv.attachToCanvas(canvas);

    // Index of the stat map inside nv.volumes (set by loadStack); the threshold
    // controls drive this volume's window.
    let statmapIdx = -1;

    // Build the volume stack [background?, statmap, atlas?] from the byte
    // traits + display params. Rebuilt whenever any volume's bytes change.
    async function loadStack() {
      const p = model.get("statmap") || {};
      const opacity = p.opacity ?? 1.0;
      const stack = [];

      const bg = bytesToFile(model.get("bg_bytes"), "background");
      const stat = bytesToFile(model.get("statmap_bytes"), p.name || "statmap");
      if (bg) stack.push({ url: bg, colormap: "gray", isColorbarVisible: false });
      // niivue draws its first volume opaque, painting voxels below the floor
      // in the lowest color. Without a background, put the stat map over its
      // own grid, windowed to black.
      else if (stat) {
        stack.push({
          url: stat,
          name: BLANK_NAME,
          limitFrames4D: 1,
          colormap: "gray",
          ...BLANK_WINDOW,
          isColorbarVisible: false,
        });
      }

      const statIdx = stat ? stack.length : -1;
      if (stat) {
        stack.push({
          url: stat,
          colormap: p.colormap || "warm",
          colormapNegative: p.colormap_negative || "",
          opacity,
          calMin: orNaN(model.get("cal_min")),
          calMax: orNaN(model.get("cal_max")),
          calMinNeg: orNaN(model.get("cal_min_neg")),
          calMaxNeg: orNaN(model.get("cal_max_neg")),
          // On a shared grid niivue blends colors, not values, which would rim
          // negative blobs with the positive colormap.
          isNearestInterpolation: !bg,
          isColorbarVisible: true,
        });
      }

      const atlasName = model.get("atlas_name") || "atlas";
      const atlas = bytesToFile(model.get("atlas_bytes"), atlasName);
      if (atlas) {
        const lut = model.get("atlas_lut");
        stack.push({
          url: atlas,
          // Colormaps are registered by name; the prefix keeps an atlas from
          // replacing a builtin such as "freesurfer".
          colormap: lut && lut.labels
            ? nv.addColormap(`atlas_${atlasName}`, lut)
            : "gray",
          opacity,
          atlasOutline: model.get("atlas_outline") || 0,
          isColorbarVisible: false,
        });
      }

      await nv.loadVolumes(stack);
      statmapIdx = statIdx;
      const vol = nv.volumes[statmapIdx];
      if (vol && vol.calMin < floorEps) {
        await nv.setVolume(statmapIdx, { calMin: clampFloor(vol.calMin) });
      }
    }

    await loadStack();
    nv.sliceType = SLICE_TYPE[model.get("slice_type")] ?? SLICE_TYPE.MULTIPLANAR;

    // --- threshold controls -> niivue + Python ---------------------------- //
    // Applies the clamped window to niivue and returns it, so the callers that
    // write back to Python send what was rendered rather than what was dragged.
    function applyWindow() {
      if (statmapIdx < 0) return null;
      const vol = nv.volumes[statmapIdx];
      const loRaw = floorInput ? parseFloat(floorInput.value) : model.get("cal_min");
      const hiRaw = ceilInput ? parseFloat(ceilInput.value) : model.get("cal_max");
      // Both edges are magnitudes: the floor stays above zero and the ceiling
      // stays above the floor.
      const lo = isNumber(loRaw) ? clampFloor(loRaw) : null;
      const floor = lo === null ? vol.calMin : lo;
      const hi = isNumber(hiRaw)
        ? Math.max(Math.abs(hiRaw), floor + floorEps)
        : null;
      const update = {};
      if (lo !== null) update.calMin = lo;
      if (hi !== null) update.calMax = hi;
      if (hi !== null && model.get("mirror_negative")) update.calMinNeg = -hi;
      if (lo !== null) update.calMaxNeg = -lo;
      nv.setVolume(statmapIdx, update);
      return { lo, hi };
    }

    if (floorInput) {
      floorInput.addEventListener("input", () => {
        const applied = applyWindow();
        const lo = applied && applied.lo !== null
          ? applied.lo
          : parseFloat(floorInput.value);
        floorValue.textContent = formatValue(lo);
        model.set("cal_min", lo);
        model.save_changes();
      });
    }
    if (ceilInput) {
      ceilInput.addEventListener("input", () => {
        const applied = applyWindow();
        const hi = applied && applied.hi !== null
          ? applied.hi
          : parseFloat(ceilInput.value);
        ceilValue.textContent = formatValue(hi);
        model.set("cal_max", hi);
        model.save_changes();
      });
    }

    // Arrow keys step the stat map's 4D frames while the pointer is over the
    // canvas. niivue's own hotkey steps the first volume: the background.
    // Capturing beats JupyterLab, which binds these keys to its headings.
    let isPointerOver = false;
    canvas.addEventListener("pointerenter", () => { isPointerOver = true; });
    canvas.addEventListener("pointerleave", () => { isPointerOver = false; });
    function onKeydown(e) {
      const delta = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      const vol = nv.volumes[statmapIdx];
      const target = e.composedPath()[0];
      if (
        !delta || !(vol?.nFrame4D > 1) || !isPointerOver ||
        e.ctrlKey || e.metaKey || e.altKey || e.shiftKey ||
        target.isContentEditable || target.matches?.("input, textarea, select")
      ) return;
      e.preventDefault();
      e.stopPropagation();
      nv.setFrame4D(vol.id, vol.frame4D + delta);
    }
    window.addEventListener("keydown", onKeydown, true);

    // --- Python -> JS reactivity ------------------------------------------ //
    const onBytes = () => loadStack();
    model.on("change:statmap_bytes", onBytes);
    model.on("change:bg_bytes", onBytes);
    model.on("change:atlas_bytes", onBytes);

    function onCalMin() {
      if (floorInput) floorInput.value = model.get("cal_min") ?? floorInput.value;
      if (floorValue) floorValue.textContent = formatValue(floorInput.value);
      applyWindow();
    }
    function onCalMax() {
      if (ceilInput) ceilInput.value = model.get("cal_max") ?? ceilInput.value;
      if (ceilValue) ceilValue.textContent = formatValue(ceilInput.value);
      applyWindow();
    }
    model.on("change:cal_min", onCalMin);
    model.on("change:cal_max", onCalMax);

    // A right-drag windows the first volume, from its own voxels. When that is
    // the blank one, pass the window on to the stat map, and keep its voxels on
    // the stat map's frame.
    nv.addEventListener("frameChange", ({ detail: { volume, frame } }) => {
      const blank = nv.volumes[0];
      if (blank.name !== BLANK_NAME) return;
      const { img, nVox3D } = volume;
      blank.img = img.subarray(frame * nVox3D, (frame + 1) * nVox3D);
    });
    nv.addEventListener("volumeUpdated", ({ detail }) => {
      const { name, calMin, calMax } = detail.volume;
      if (name !== BLANK_NAME || calMin > 1e36) return;
      nv.setVolume(0, BLANK_WINDOW);
      const [lo, hi] = [Math.abs(calMin), Math.abs(calMax)].sort((a, b) => a - b);
      model.set("cal_min", clampFloor(calMin * calMax > 0 ? lo : 0));
      model.set("cal_max", hi);
      onCalMin();
      onCalMax();
      model.save_changes();
    });
    // Keep JupyterLab's cell menu from opening over a right-drag.
    canvas.addEventListener("contextmenu", (e) => e.stopPropagation());

    model.on("change:slice_type", () => {
      nv.sliceType = SLICE_TYPE[model.get("slice_type")] ?? SLICE_TYPE.MULTIPLANAR;
    });
    model.on("change:colorbar", () => {
      nv.isColorbarVisible = model.get("colorbar");
    });
    model.on("change:atlas_outline", () =>
      nv.setAtlasOutline(model.get("atlas_outline") || 0),
    );

    // destroy() frees niivue's resources but not the WebGL context; drop that
    // too so repeated cell runs don't leak contexts (browsers cap them).
    return () => {
      window.removeEventListener("keydown", onKeydown, true);
      nv.destroy();
      canvas
        .getContext("webgl2")
        ?.getExtension("WEBGL_lose_context")
        ?.loseContext();
    };
  },
};
