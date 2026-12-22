/* Interactive transition matrix for docs/features/xt_models.ipynb.

   Click on a cell of the pitch to see where the ball goes from there. The data is
   in xt_transitions_data.js, which is written by the xt_models notebook. */
(async () => {
  const root = document.getElementById("xt-transitions");
  if (!root) return;

  const LENGTH = 106, WIDTH = 68;
  const STEP = 0.25; // width of a colour bin in percent
  const N_BINS = 8; // the last bin holds everything above 1.75%

  const style = document.createElement("style");
  style.textContent = `
    #xt-transitions {
      --none: #f3f3f3; --line: #8a8a8a; --select: #c2410c; --text-soft: #5c5c5c;
      --b1: #cce3fd; --b2: #9dc8f7; --b3: #6aabf1; --b4: #338ced;
      --b5: #2370cd; --b6: #1757ac; --b7: #0f4a96; --b8: #0a2c5c;
      position: relative; margin: 1.5rem 0;
    }
    html[data-theme="dark"] #xt-transitions {
      --none: #262626; --line: #8a8a8a; --select: #ff9a4d; --text-soft: #b0b0b0;
      --b1: #0e3d7e; --b2: #1757ac; --b3: #2370cd; --b4: #338ced;
      --b5: #6aabf1; --b6: #9dc8f7; --b7: #cce3fd; --b8: #f2f8ff;
    }
    #xt-transitions .stats { display: flex; flex-wrap: wrap; gap: .25rem 2rem; margin-bottom: .5rem; }
    #xt-transitions .stats strong { font-size: 1.35rem; margin-right: .35rem; font-variant-numeric: tabular-nums; }
    #xt-transitions .soft { color: var(--text-soft); font-size: .9rem; }
    #xt-transitions svg { display: block; width: 100%; height: auto; cursor: pointer; }
    #xt-transitions svg:focus { outline: none; }
    #xt-transitions svg:focus-visible { outline: 2px solid var(--select); }
    #xt-transitions .lines { fill: none; stroke: var(--line); stroke-width: .3; pointer-events: none; }
    #xt-transitions .hover { fill: none; stroke: currentColor; stroke-width: .3; pointer-events: none; }
    #xt-transitions .select { fill: none; stroke: var(--select); stroke-width: .6; pointer-events: none; }
    #xt-transitions .shot { stroke: var(--select); stroke-width: .6; stroke-dasharray: 1.4 1; pointer-events: none; }
    #xt-transitions .legend { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem; margin-top: .5rem; }
    #xt-transitions .swatches { display: flex; }
    #xt-transitions .swatches i { width: 1.6rem; height: .8rem; }
    #xt-transitions .tip {
      position: absolute; pointer-events: none; padding: .2rem .5rem; border-radius: 4px; font-size: .85rem;
      white-space: nowrap; background: var(--pst-color-background, #fff); border: 1px solid var(--line);
      transform: translate(-50%, calc(-100% - 10px));
    }`;
  document.head.append(style);

  const data = window.xtTransitions;
  let moves;
  try {
    const bytes = Uint8Array.from(atob(data.moves), (c) => c.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    moves = new Uint16Array(await new Response(stream).arrayBuffer()); // in 0.01%
  } catch (error) {
    root.textContent = "The interactive figure could not be loaded.";
    return;
  }

  const [nX, nY] = data.bins;
  const nCells = nX * nY;
  const cellLength = LENGTH / nX, cellWidth = WIDTH / nY;
  // the index runs over y first, and y points up on the pitch but down in an svg
  const xOf = (i) => Math.floor(i / nY) * cellLength - LENGTH / 2;
  const yOf = (i) => WIDTH / 2 - ((i % nY) + 1) * cellWidth;
  const percent = (value) => `${Math.round(value)}%`;

  const svgElement = (name, attributes, parent) => {
    const element = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    parent.append(element);
    return element;
  };
  const htmlElement = (name, className, parent, text = "") => {
    const element = document.createElement(name);
    element.className = className;
    element.textContent = text;
    parent.append(element);
    return element;
  };

  root.replaceChildren();
  const stats = htmlElement("div", "stats", root);
  stats.setAttribute("aria-live", "polite");
  const addStat = (label) => {
    const stat = htmlElement("span", "", stats);
    const value = htmlElement("strong", "", stat);
    const name = htmlElement("span", "soft", stat, label);
    return { value, name };
  };
  const successful = addStat("successful ball moves");
  const failed = addStat("failed ball moves or lost balls");
  const shots = addStat("shots");

  const svg = svgElement("svg", {
    viewBox: "-54 -35 108 70", tabindex: 0, role: "application",
    "aria-label": "Pitch with the transition matrix of the selected cell, use the arrow keys to select another cell",
  }, root);
  const cells = Array.from({ length: nCells }, (_, i) => svgElement("rect", {
    // a small overlap prevents hairlines between the cells
    x: xOf(i), y: yOf(i), width: cellLength + 0.05, height: cellWidth + 0.05,
  }, svg));

  const lines = svgElement("g", { class: "lines" }, svg);
  svgElement("rect", { x: -53, y: -34, width: 106, height: 68 }, lines);
  svgElement("path", { d: "M0 -34V34" }, lines);
  svgElement("circle", { r: 9.15 }, lines);
  for (const side of [-1, 1]) {
    svgElement("path", {
      d: `M${side * 53} -20.16H${side * 36.5}V20.16H${side * 53}M${side * 53} -9.16H${side * 47.5}V9.16H${side * 53}` +
        `M${side * 36.5} -7.31A9.15 9.15 0 0 ${side < 0 ? 1 : 0} ${side * 36.5} 7.31M${side * 53} -3.66H${side * 54}V3.66H${side * 53}`,
    }, lines);
    svgElement("circle", { cx: side * 42, r: 0.2 }, lines);
  }
  const shotLine = svgElement("line", { class: "shot", x2: 53, y2: 0 }, svg);
  const hoverBox = svgElement("rect", { class: "hover", width: cellLength, height: cellWidth, visibility: "hidden" }, svg);
  const selectBox = svgElement("rect", { class: "select", width: cellLength, height: cellWidth }, svg);

  const legend = htmlElement("div", "legend soft", root);
  htmlElement("span", "", legend, "Ball ends in this cell: 0%");
  const swatches = htmlElement("span", "swatches", legend);
  for (let bin = 0; bin <= N_BINS; bin++) {
    htmlElement("i", "", swatches).style.background = bin ? `var(--b${bin})` : "var(--none)";
  }
  htmlElement("span", "", legend, `more than ${(N_BINS - 1) * STEP}%`);
  htmlElement("span", "", legend, "· The team plays from left to right");
  const tip = htmlElement("div", "tip", root);
  tip.hidden = true;

  let selected = data.start;
  const share = (to) => moves[selected * nCells + to] / 100;

  const select = (index) => {
    selected = index;
    cells.forEach((cell, i) => {
      const bin = Math.min(Math.ceil(share(i) / STEP), N_BINS);
      cell.style.fill = bin ? `var(--b${bin})` : "var(--none)";
    });
    selectBox.setAttribute("x", xOf(index));
    selectBox.setAttribute("y", yOf(index));
    shotLine.setAttribute("x1", xOf(index) + cellLength / 2);
    shotLine.setAttribute("y1", yOf(index) + cellWidth / 2);

    const [move, shot] = [data.successful[index], data.shots[index]];
    const hasEvents = data.has_events[index];
    // the more often there is a shot, the clearer the line to the goal
    shotLine.style.opacity = shot < 1 ? 0 : 0.25 + 0.75 * Math.min(shot / 40, 1);
    successful.value.textContent = hasEvents ? percent(move) : "–";
    shots.value.textContent = hasEvents ? percent(shot) : "–";
    // the shown percentages always add up to 100
    failed.value.textContent = hasEvents ? percent(100 - Math.round(move) - Math.round(shot)) : "–";
    shots.name.textContent = `shots (xG = ${data.xg[index].toFixed(2)})`;
  };

  const cellAt = (event) => {
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    const x = Math.floor((point.x + LENGTH / 2) / cellLength);
    const y = Math.floor((WIDTH / 2 - point.y) / cellWidth);
    return x >= 0 && x < nX && y >= 0 && y < nY ? x * nY + y : null;
  };
  const hideTip = () => {
    tip.hidden = true;
    hoverBox.setAttribute("visibility", "hidden");
  };

  svg.addEventListener("click", (event) => {
    const index = cellAt(event);
    if (index !== null) select(index);
    hideTip();
  });
  svg.addEventListener("pointermove", (event) => {
    const index = cellAt(event);
    if (index === null || event.pointerType === "touch") return hideTip();
    hoverBox.setAttribute("x", xOf(index));
    hoverBox.setAttribute("y", yOf(index));
    hoverBox.setAttribute("visibility", "visible");
    tip.textContent = `${share(index).toFixed(2)}% ends here`;
    tip.hidden = false;
    const box = root.getBoundingClientRect();
    const margin = tip.offsetWidth / 2;
    tip.style.left = `${Math.min(Math.max(event.clientX - box.left, margin), box.width - margin)}px`;
    tip.style.top = `${event.clientY - box.top}px`;
  });
  svg.addEventListener("pointerleave", hideTip);
  svg.addEventListener("keydown", (event) => {
    const [dx, dy] = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key] || [];
    if (dx === undefined) return;
    event.preventDefault();
    event.stopPropagation(); // the theme uses the arrow keys to go to another page
    const x = Math.min(Math.max(Math.floor(selected / nY) + dx, 0), nX - 1);
    const y = Math.min(Math.max((selected % nY) + dy, 0), nY - 1);
    select(x * nY + y);
  });

  select(selected);
})();
