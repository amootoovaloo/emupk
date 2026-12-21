// The interactive figure of the home page: emupk itself, evaluated in the browser.
// tools/make_demo.py exports the trained model.

/** The emulator: a function from the parameters, with z, to P(k), and its wavenumbers. */
export function buildModel(description, buffer) {
  const get = (name) => {
    const { offset, length, type } = description.arrays[name];
    return type === "<f8" ? new Float64Array(buffer, offset, length) : new Float32Array(buffer, offset, length);
  };
  const names = Object.keys(description.priors);
  const k = get("k");
  const logK = k.map(Math.log);
  const zWeights = get("z_weights");
  const nodes = zWeights.length / (Math.round(description.z_max / description.z_step) + 1);
  const parts = ["linear_power", "growth", "nonlinear_boost"].map((name) => {
    const part = { name };
    for (const key of ["inputs", "centre", "scale", "x_train", "variance", "inverse_squares", "beta", "alpha", "table"])
      part[key] = get(`${name}/${key}`);
    part.d = part.inputs.length;
    part.count = part.variance.length;
    part.n = part.x_train.length / part.d;
    part.nk = name === "growth" ? 1 : k.length;
    part.nz = name === "linear_power" ? 1 : nodes;
    return part;
  });

  /** The mean and the patterns of a component at one redshift, kept until the redshift changes. */
  function patternsAt(part, step) {
    if (part.nz === 1) return part.table;
    if (part.step !== step) {
      part.step = step;
      part.patterns ??= new Float64Array((part.count + 1) * part.nk);
      for (let j = 0; j < part.patterns.length; j++) {
        let sum = 0;
        for (let m = 0; m < nodes; m++) sum += zWeights[step * nodes + m] * part.table[j * nodes + m];
        part.patterns[j] = sum;
      }
    }
    return part.patterns;
  }

  /** Add ln of one component to `out`. */
  function addComponent(part, theta, step, out) {
    const { d, n, count, nk } = part;
    const patterns = patternsAt(part, step);
    const add = (weight, g) => {
      for (let j = 0; j < out.length; j++) out[j] += weight * patterns[g * nk + (nk === 1 ? 0 : j)];
    };
    const x = Array.from({ length: d }, (_, i) => part.scale[i] * (theta[part.inputs[i]] - part.centre[i]));
    const squares = new Float64Array(n * d);
    for (let t = 0; t < n; t++)
      for (let i = 0; i < d; i++) squares[t * d + i] = (part.x_train[t * d + i] - x[i]) ** 2;
    add(1, 0);
    for (let g = 0; g < count; g++) {
      const b = g * (1 + 2 * d);
      let weight = part.beta[b];
      for (let i = 0; i < d; i++) weight += part.beta[b + 1 + i] * x[i] + part.beta[b + 1 + d + i] * x[i] * x[i];
      let residual = 0;
      for (let t = 0; t < n; t++) {
        let distance = 0;
        for (let i = 0; i < d; i++) distance += squares[t * d + i] * part.inverse_squares[g * d + i];
        residual += Math.exp(-0.5 * distance) * part.alpha[g * n + t];
      }
      add(weight + part.variance[g] * residual, g + 1);
    }
  }

  function power(cosmo) {
    const theta = names.map((name) => cosmo[name]);
    const step = Math.round((cosmo.z ?? 0) / description.z_step);
    const amplitude = cosmo["ln10^{10}A_s"], tilt = cosmo.n_s, shift = Math.log(cosmo.h / description.k_pivot);
    const out = logK.map((value) => amplitude + tilt * (value + shift));
    for (const part of parts) addComponent(part, theta, step, out);
    return out.map(Math.exp);
  }
  /** P(k) of CLASS where the dials stop, at redshift z. */
  const classTable = get("class");
  function classPower(z) {
    const step = Math.round(z / description.z_step);
    return Float64Array.from(k, (_, j) => {
      let sum = 0;
      for (let m = 0; m < nodes; m++) sum += zWeights[step * nodes + m] * classTable[j * nodes + m];
      return Math.exp(sum);
    });
  }
  return { k, names, power, classPower };
}

/** How long ago light at this redshift was emitted, in billions of years. */
export function yearsAgo(cosmo) {
  const matter = (cosmo.omega_cdm + cosmo.omega_b + 0.00064) / cosmo.h ** 2, radiation = 4.2e-5 / cosmo.h ** 2;
  const steps = 200, width = cosmo.z / steps;
  let sum = 0;
  for (let n = 0; n < steps; n++) {
    const a = 1 + (n + 0.5) * width;
    sum += width / (a * Math.sqrt(matter * a ** 3 + radiation * a ** 4 + 1 - matter - radiation));
  }
  return (9.7779 / cosmo.h) * sum;
}

const LABELS = {
  omega_cdm: ["ω", "cdm", "how much dark matter there is"],
  omega_b: ["ω", "b", "how much ordinary matter there is"],
  "ln10^{10}A_s": ["A", "s", "how strong the first fluctuations were"],
  n_s: ["n", "s", "how they were spread over scales"],
  h: ["h", "", "how fast the Universe expands today"],
  z: ["z", "", "how far back in time we look"],
};
const DIGITS = { omega_cdm: 3, omega_b: 4, n_s: 3, h: 3, z: 2 };
const SUPERSCRIPT = "×10⁻⁹";
const written = (name, value) =>
  name === "ln10^{10}A_s" ? `${(Math.exp(value) / 10).toFixed(2)} ${SUPERSCRIPT}` : value.toFixed(DIGITS[name]);

const WIDTH = 800, HEIGHT = 510;
const PLOT = { left: 68, right: 782, top: 22, bottom: 322 };
const DIAL = { y: 424, radius: 41, first: 92, step: 124 };
const TRAIL = 12;
const ease = (t) => ((t = Math.min(1, Math.max(0, t))), t * t * t * (t * (6 * t - 15) + 10));

/** Make an SVG element. */
function make(tag, attributes, parent, text) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  parent?.append(element);
  return element;
}

/** Write a symbol with a subscript into a text element. */
function symbol(parent, [letter, sub]) {
  make("tspan", { "font-style": "italic" }, parent, letter);
  if (sub) make("tspan", { dy: 5, "font-size": "70%" }, parent, sub);
  return parent;
}

/** Where a dial points, for a value from 0 to 1. */
const dialAngle = (fraction) => Math.PI * (1.25 - 1.5 * fraction);
const dialPoint = (cx, fraction) => {
  const angle = dialAngle(fraction);
  return [cx + DIAL.radius * Math.cos(angle), DIAL.y - DIAL.radius * Math.sin(angle)];
};
function dialArc(cx, fraction) {
  const [x0, y0] = dialPoint(cx, 0), [x1, y1] = dialPoint(cx, fraction);
  return `M${x0} ${y0}A${DIAL.radius} ${DIAL.radius} 0 ${fraction * 1.5 > 1 ? 1 : 0} 1 ${x1} ${y1}`;
}

/** Put the figure into `host`. It plays by itself until someone turns a dial. */
export async function mount(host, folder) {
  const [description, buffer] = await Promise.all([
    fetch(`${folder}/emupk-demo.json`).then((r) => r.json()),
    fetch(`${folder}/emupk-demo.bin`).then((r) => r.arrayBuffer()),
  ]);
  const model = buildModel(description, buffer);
  const priors = { ...description.priors, z: [0, description.z_max] };
  const start = { ...description.start, z: 0 }, stop = { ...description.stop, z: 0 };
  const controls = [...model.names, "z"];
  const cosmo = { ...start };
  const fractionOf = (name) => (cosmo[name] - priors[name][0]) / (priors[name][1] - priors[name][0]);

  // ---- the plot
  const svg = make("svg", { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, class: "demo", role: "group" });
  svg.setAttribute("aria-label", "The matter power spectrum, with a dial for each cosmological parameter and for the redshift");
  const xOf = (k) => PLOT.left + ((Math.log10(k) - Math.log10(model.k[0])) / (Math.log10(model.k.at(-1)) - Math.log10(model.k[0]))) * (PLOT.right - PLOT.left);
  const xs = Array.from(model.k, (k) => xOf(k).toFixed(1));
  let top = 1750;
  const yOf = (value) => PLOT.bottom - (value / top) * (PLOT.bottom - PLOT.top);
  const line = (values, count = values.length) => {
    let path = "";
    for (let j = 0; j < count; j++) path += `${j ? "L" : "M"}${xs[j]} ${yOf(values[j]).toFixed(1)}`;
    return path;
  };
  const timesK = (values) => Float64Array.from(values, (value, j) => value * model.k[j]);

  const axes = make("g", { class: "axes" }, svg);
  make("path", { d: `M${PLOT.left} ${PLOT.top}V${PLOT.bottom}H${PLOT.right}`, fill: "none" }, axes);
  for (const [k, text] of [[0.01, "0.01"], [0.1, "0.1"], [1, "1"], [10, "10"]]) {
    make("path", { d: `M${xOf(k)} ${PLOT.bottom}v-5` }, axes);
    make("text", { x: xOf(k), y: PLOT.bottom + 17, "text-anchor": "middle" }, axes, text);
  }
  const xTitle = make("text", { class: "x-title", x: (PLOT.left + PLOT.right) / 2, y: PLOT.bottom + 36, "text-anchor": "middle" }, axes);
  make("tspan", { "font-style": "italic" }, xTitle, "k");
  make("tspan", {}, xTitle, "  [h/Mpc]");
  const yTitle = make("text", { transform: `translate(17 ${(PLOT.top + PLOT.bottom) / 2}) rotate(-90)`, "text-anchor": "middle" }, axes);
  make("tspan", { "font-style": "italic" }, yTitle, "k P(k)");
  make("tspan", {}, yTitle, "  [(Mpc/h)²]");
  const ticks = make("g", {}, axes);
  const drawTicks = () => {
    ticks.replaceChildren();
    const step = top > 2600 ? 1000 : top > 1200 ? 500 : top > 600 ? 200 : 100;
    for (let value = 0; value <= top; value += step) {
      make("path", { d: `M${PLOT.left} ${yOf(value)}h5` }, ticks);
      make("text", { x: PLOT.left - 7, y: yOf(value) + 4, "text-anchor": "end", class: "y-number" }, ticks, value);
    }
  };

  let reference = { ...start };
  const before = make("path", { class: "before" }, svg);
  const trail = Array.from({ length: TRAIL }, () => make("path", { class: "trail" }, svg));
  const curve = make("path", { class: "curve" }, svg);
  const exact = make("path", { class: "exact" }, svg);
  const meaning = make("text", { x: PLOT.left + 20, y: PLOT.top + 22, class: "meaning" }, svg);
  const when = make("text", { x: PLOT.right - 4, y: PLOT.top + 49, "text-anchor": "end", class: "when" }, svg);
  const speed = make("g", { class: "speed", opacity: 0 }, svg);
  // the name and its time in one line of text, so that they never overlap
  const timing = (parent, y, name, nameClass) => {
    const text = make("text", { x: PLOT.left + 20, y }, parent);
    make("tspan", { class: nameClass }, text, name);
    return make("tspan", { dx: 12 }, text);
  };
  const emulatorTime = timing(speed, PLOT.top + 22, "emupk", "name");
  const classLine = make("g", {}, speed);
  timing(classLine, PLOT.top + 49, "CLASS", "name exact-name").textContent = `${description.class_seconds} seconds`;

  const say = (name) => {
    meaning.replaceChildren();
    if (!name) return;
    symbol(meaning, LABELS[name]);
    make("tspan", { dy: LABELS[name][1] ? -5 : 0 }, meaning, `:  ${LABELS[name][2]}`);
  };

  // ---- the dials
  const dials = {};
  controls.forEach((name, n) => {
    const cx = DIAL.first + n * DIAL.step;
    const group = make("g", { class: "dial", tabindex: 0, role: "slider" }, svg);
    group.setAttribute("aria-label", `${name}: ${LABELS[name][2]}`);
    group.setAttribute("aria-valuemin", priors[name][0]);
    group.setAttribute("aria-valuemax", priors[name][1]);
    make("circle", { cx, cy: DIAL.y, r: DIAL.radius + 22, class: "target" }, group);
    make("circle", { cx, cy: DIAL.y, r: DIAL.radius - 9, class: "ring" }, group);
    make("path", { d: dialArc(cx, 1), class: "track" }, group);
    const arc = make("path", { class: "arc" }, group);
    const knob = make("circle", { r: 7.5, class: "knob" }, group);
    symbol(make("text", { x: cx, y: DIAL.y + 5, "text-anchor": "middle", class: "label" }, group), LABELS[name]);
    const value = make("text", { x: cx, y: DIAL.y + 62, "text-anchor": "middle", class: "value" }, group);
    dials[name] = { group, update(active) {
      const fraction = fractionOf(name), [x, y] = dialPoint(cx, fraction);
      arc.setAttribute("d", dialArc(cx, Math.max(fraction, 0.001)));
      knob.setAttribute("cx", x);
      knob.setAttribute("cy", y);
      knob.setAttribute("r", 7.5 + 2.5 * active);
      value.textContent = written(name, cosmo[name]);
      group.setAttribute("aria-valuenow", cosmo[name].toPrecision(4));
      group.setAttribute("aria-valuetext", written(name, cosmo[name]));
    } };

    const set = (fraction) => {
      const [low, high] = priors[name];
      takeOver(name);
      cosmo[name] = low + Math.min(1, Math.max(0, fraction)) * (high - low);
    };
    let held = false;
    const follow = (event) => {
      const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
      let angle = Math.atan2(DIAL.y - point.y, point.x - cx);
      if (angle < -Math.PI / 2) angle += 2 * Math.PI;
      const fraction = (1.25 * Math.PI - angle) / (1.5 * Math.PI);
      // do not jump over the gap at the bottom of the dial
      if (event.type === "pointerdown" || Math.abs(fraction - fractionOf(name)) < 0.5) set(fraction);
    };
    group.addEventListener("pointerdown", (event) => { held = true; group.setPointerCapture(event.pointerId); group.focus({ preventScroll: true }); follow(event); });
    group.addEventListener("pointermove", (event) => held && follow(event));
    for (const type of ["pointerup", "pointercancel"]) group.addEventListener(type, () => (held = false));
    group.addEventListener("keydown", (event) => {
      const move = { ArrowUp: 0.02, ArrowRight: 0.02, ArrowDown: -0.02, ArrowLeft: -0.02, PageUp: 0.1, PageDown: -0.1 }[event.key];
      if (move === undefined && event.key !== "Home" && event.key !== "End") return;
      event.preventDefault();
      set(event.key === "Home" ? 0 : event.key === "End" ? 1 : fractionOf(name) + move);
    });
  });

  const bar = document.createElement("div");
  bar.className = "demo-bar";
  // the key: the line of the emulator, and the line that it is compared with
  const key = document.createElement("div");
  key.className = "key";
  const entry = () => {
    const item = document.createElement("span");
    const sample = make("svg", { viewBox: "0 0 30 10", class: "sample", "aria-hidden": "true" });
    const path = make("path", { d: "M2 5H28" }, sample);
    const name = document.createElement("span");
    item.append(sample, name);
    key.append(item);
    return (kind, text) => { path.setAttribute("class", kind); name.textContent = text; };
  };
  entry()("curve", "emupk");
  const compared = entry();
  const hint = document.createElement("span");
  hint.className = "hint";
  const button = document.createElement("button");
  button.type = "button";
  bar.append(key, hint, button);
  const card = document.createElement("div");
  card.className = "demo-card";
  card.append(svg, bar);
  host.replaceChildren(card);

  // ---- drawing
  let playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
  let past = [], lastTrail = 0, active = null, milliseconds = 1, dirty = true, clock = 0, last = 0, visible = true;

  function draw(now, scene) {
    const begin = performance.now();
    const values = timesK(model.power(cosmo));
    milliseconds += 0.08 * (performance.now() - begin - milliseconds);
    // zoom in a little on the smaller spectra of the past
    const wanted = Math.max(1750 / (1 + cosmo.z) ** 0.8, 1.18 * Math.max(...values));
    if (Math.abs(wanted - top) > 2) { top += 0.25 * (wanted - top); dirty = true; } else top = wanted;
    drawTicks();
    if (now - lastTrail > 55) { past.unshift(values); past.length = Math.min(past.length, TRAIL); lastTrail = now; }
    trail.forEach((path, n) => {
      path.setAttribute("d", past[n] ? line(past[n]) : "");
      path.setAttribute("opacity", 0.55 * (1 - n / TRAIL) ** 1.5);
    });
    curve.setAttribute("d", line(values));
    // both references are at the redshift of the curve
    before.setAttribute("d", playing ? "" : line(timesK(model.power({ ...reference, z: cosmo.z }))));
    exact.setAttribute("d", scene.drawn > 0 ? line(timesK(model.classPower(cosmo.z)), Math.max(1, Math.round(scene.drawn * values.length))) : "");
    when.textContent = cosmo.z < 0.005 ? "" : `looking back ${yearsAgo(cosmo).toFixed(1)} billion years`;
    exact.setAttribute("opacity", scene.shown);
    meaning.setAttribute("opacity", scene.meaning);
    speed.setAttribute("opacity", scene.speed);
    classLine.setAttribute("opacity", playing ? 1 : 0);
    if (!playing) hint.textContent = userHint();
    emulatorTime.textContent = playing ? "about 1 millisecond" : `${milliseconds.toFixed(1)} ms, in your browser`;
    for (const [name, dial] of Object.entries(dials)) dial.update(name === active ? 1 : 0);
  }

  // the same scenes as the film of tools/make_animation.py, in seconds
  const HOLD = 0.6, SWEEP = 1.5, REDSHIFT = 4, MOVE = 1.3, DRAW = 0.9, COMPARE = 1.4, BACK = 1.1;
  const parameters = HOLD + SWEEP * model.names.length, total = parameters + MOVE + DRAW + COMPARE + REDSHIFT + BACK;
  const between = (a, b, t) => { for (const name of controls) cosmo[name] = a[name] + ease(t) * (b[name] - a[name]); };
  function sceneAt(time) {
    const scene = { drawn: 0, shown: 1, meaning: 0, speed: 0 };
    active = null;
    if (time < HOLD) Object.assign(cosmo, start);
    else if (time < parameters) {
      const n = Math.floor((time - HOLD) / SWEEP), t = (time - HOLD) / SWEEP - n;
      active = model.names[n];
      const reach = 0.88 * Math.min(start[active] - priors[active][0], priors[active][1] - start[active]);
      Object.assign(cosmo, start);
      cosmo[active] += reach * Math.sin(2 * Math.PI * ease(t));
      say(active);
      scene.meaning = Math.min(1, 6 * t, 6 * (1 - t));
    } else if ((time -= parameters) < MOVE) between(start, stop, time / MOVE);
    else if ((time -= MOVE) < DRAW + COMPARE + REDSHIFT) {
      // CLASS appears, and then goes back in time together with the emulator
      const t = Math.max(0, (time - DRAW - COMPARE) / REDSHIFT);
      Object.assign(cosmo, stop);
      cosmo.z = priors.z[1] * ease(1 - Math.abs(2 * t - 1));
      if (t > 0) active = "z";
      scene.drawn = ease(time / DRAW);
      scene.speed = ease((2 * time) / DRAW - 1);
    } else {
      const t = (time - DRAW - COMPARE - REDSHIFT) / BACK;
      between(stop, start, t);
      scene.drawn = 1;
      scene.shown = scene.speed = Math.max(0, 1 - 4 * t);
    }
    return scene;
  }

  /** Stop the film, and remember this cosmology as the start. */
  function stopHere() {
    playing = false;
    past = [];
    reference = { ...cosmo };
  }
  function takeOver(name) {
    if (playing) stopHere();
    active = name;
    say(null);
    dirty = true;
    describe();
  }
  function userHint() {
    if (!active) return "Turn a dial";
    const text = LABELS[active][2];
    return text[0].toUpperCase() + text.slice(1);
  }
  function describe() {
    hint.textContent = playing ? "Turn a dial yourself" : userHint();
    if (playing) compared("exact", "CLASS");
    else compared("before", "where you started");
    button.textContent = playing ? "Pause" : "Play";
  }
  button.addEventListener("click", () => {
    active = null;
    if (playing) stopHere();
    else [playing, clock, past] = [true, 0, []];
    dirty = true;
    describe();
  });
  new IntersectionObserver(([entry]) => (visible = entry.isIntersecting)).observe(svg);

  function frame(now) {
    const elapsed = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (visible && playing) {
      clock = (clock + elapsed) % total;
      draw(now, sceneAt(clock));
    } else if (visible && (dirty || past.length)) {
      dirty = false;
      draw(now, { drawn: 0, shown: 0, meaning: 0, speed: 1 });
      // let the trail fade once the dial is still
      if (past.length > 1 && past.every((values) => values[0] === past[0][0] && values[150] === past[0][150])) past = [];
    }
    requestAnimationFrame(frame);
  }
  describe();
  requestAnimationFrame((now) => { last = now; frame(now); });
  return { cosmo, model };
}
