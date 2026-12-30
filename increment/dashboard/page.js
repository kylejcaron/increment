// The theme, the choices (tabs and controls) and the metric panel. Nothing here changes a number.
const root = document.documentElement;
const theme = document.getElementById("theme");
theme.addEventListener("click", () => {
  const dark = root.dataset.theme !== "dark";
  root.dataset.theme = dark ? "dark" : "light";
  theme.querySelector(".theme-toggle-mark").textContent = dark ? "☀" : "☾";
  theme.querySelector(".theme-toggle-label").textContent = dark ? "Light mode" : "Dark mode";
});

// The choices are "key:value" pairs in main's data-state, one value per key.
const main = document.querySelector("main");
const pairsOf = (text) => text.split(" ").map((pair) => pair.split(":"));
const state = new Map(pairsOf(main.dataset.state));
const holds = (pairs) => pairsOf(pairs).every(([key, value]) => state.get(key) === value);
function update() {
  main.dataset.state = [...state].map(([key, value]) => `${key}:${value}`).join(" ");
  for (const block of document.querySelectorAll("[data-when]")) block.hidden = !holds(block.dataset.when);
  for (const control of document.querySelectorAll("[data-set]")) {
    const on = holds(control.dataset.set);
    if (control.type === "checkbox") control.checked = on;
    if (control.getAttribute("role") === "tab") control.setAttribute("aria-selected", String(on));
    if (control.hasAttribute("aria-pressed")) control.setAttribute("aria-pressed", String(on));
  }
}
document.addEventListener("click", (event) => {
  const control = event.target.closest("[data-set]");
  if (!control) return;
  if (control.type === "checkbox") {
    const [key, value] = control.dataset.set.split(":");
    state.set(key, control.checked ? value : control.dataset.else.split(":")[1]);
  } else {
    for (const [key, value] of pairsOf(control.dataset.set)) state.set(key, value);
  }
  update();
});
// A page with one pane has no tablist; its keys would find nothing to move between.
const tabs = [...document.querySelectorAll('[role="tab"]')];
document.querySelector('[role="tablist"]')?.addEventListener("keydown", (event) => {
  const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
  const at = tabs.indexOf(document.activeElement);
  if (at < 0 || (!step && !["Home", "End"].includes(event.key))) return;
  event.preventDefault();
  const to =
    event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : (at + step + tabs.length) % tabs.length;
  tabs[to].focus();
  tabs[to].click();
});

const panel = document.getElementById("panel");
const sections = [...panel.querySelectorAll(":scope > section")];
const buttons = [...document.querySelectorAll("button.metric")];
let opener = null;
for (const button of buttons) button.setAttribute("aria-expanded", "false");
function openMetric(button) {
  const shown = sections.find((section) => section.dataset.metric === button.dataset.metric);
  if (!shown) return; // a saved result by segment may have a metric that the first one lacks
  if (opener) opener.setAttribute("aria-expanded", "false");
  opener = button;
  button.setAttribute("aria-expanded", "true");
  for (const section of sections) section.hidden = section !== shown;
  panel.hidden = false;
  shown.querySelector("h3").focus();
}
function closePanel() {
  if (panel.hidden) return;
  panel.hidden = true;
  if (opener) opener.setAttribute("aria-expanded", "false");
  if (opener) opener.focus();
  opener = null;
}
for (const button of buttons) button.addEventListener("click", () => openMetric(button));
panel.addEventListener("click", (event) => {
  if (event.target.closest(".close")) closePanel();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") closePanel();
});
update();
