// The theme, the tabs, and the metric panel opened from a metric's name. Nothing here changes a number.
const root = document.documentElement;
const theme = document.getElementById("theme");
theme.addEventListener("click", () => {
  const dark = root.dataset.theme !== "dark";
  root.dataset.theme = dark ? "dark" : "light";
  theme.querySelector(".theme-toggle-mark").textContent = dark ? "☀" : "☾";
  theme.querySelector(".theme-toggle-label").textContent = dark ? "Light mode" : "Dark mode";
});
const tabs = [...document.querySelectorAll('[role="tab"]:not(:disabled)')];
document.querySelector('[role="tablist"]').addEventListener("keydown", (event) => {
  const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
  const at = tabs.indexOf(document.activeElement);
  if (!step || at < 0) return;
  event.preventDefault();
  tabs[(at + step + tabs.length) % tabs.length].focus();
});

const panel = document.getElementById("panel");
const sections = [...panel.querySelectorAll(":scope > section")];
const buttons = [...document.querySelectorAll("button.metric")];
let opener = null;
for (const button of buttons) button.setAttribute("aria-expanded", "false");
function openMetric(button) {
  if (opener) opener.setAttribute("aria-expanded", "false");
  opener = button;
  button.setAttribute("aria-expanded", "true");
  let shown = null;
  for (const section of sections) {
    section.hidden = section.dataset.metric !== button.dataset.metric;
    if (!section.hidden) shown = section;
  }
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
