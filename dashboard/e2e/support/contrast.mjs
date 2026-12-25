// Which visible texts can hardly be read?
//
// The dark theme gives the shades other meanings (app/globals.css): zinc-900 is
// light, and text-zinc-100 nearly black. Written with their usual meaning they
// come out black on black, five times until Phase 205. Counted as WCAG does,
// where 4.5 is the least for small text. What is switched off is left out.
// `where` is a locator. What fades in is not to be measured before it is there.
export const unreadable = (where, least = 4.5) => where.evaluate((root, least) => {
  const canvas = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  const rgba = (color) => {
    canvas.clearRect(0, 0, 1, 1);
    canvas.fillStyle = color;
    canvas.fillRect(0, 0, 1, 1);
    const [r, g, b, a] = canvas.getImageData(0, 0, 1, 1).data;
    return [r, g, b, a / 255];
  };
  const over = (top, below) =>
    [0, 1, 2].map((i) => top[i] * top[3] + below[i] * (1 - top[3]));
  const light = (color) => {
    const [r, g, b] = color.map((v) =>
      v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const found = new Map();
  const texts = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  while (texts.nextNode()) {
    const text = texts.currentNode.textContent.trim();
    const element = texts.currentNode.parentElement;
    if (!text || element.closest("script, style, noscript, option, .xterm, :disabled, [aria-disabled=true]")
        || !element.checkVisibility({ opacityProperty: true, visibilityProperty: true })) continue;
    const around = [];
    let opacity = 1;
    for (let e = element; e; e = e.parentElement) {
      const style = getComputedStyle(e);
      opacity *= Number(style.opacity);
      around.unshift(rgba(style.backgroundColor));
    }
    const behind = around.reduce((below, layer) => over(layer, below), [0, 0, 0]);
    const style = getComputedStyle(element);
    const [r, g, b, a] = rgba(element instanceof SVGElement ? style.fill : style.color);
    const [x, y] = [light(over([r, g, b, a * opacity], behind)), light(behind)].sort((p, q) => q - p);
    const contrast = (x + 0.05) / (y + 0.05);
    if (contrast < least)
      found.set(`${contrast.toFixed(1)} "${text.slice(0, 40)}" ${element.getAttribute("class") ?? ""}`, true);
  }
  return [...found.keys()];
}, least);
