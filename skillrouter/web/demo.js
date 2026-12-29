const element = id => document.getElementById(id);
const controls = ["scenario", "method", "selector", "budget"].map(element);
const number = new Intl.NumberFormat("en");
let currentRequest = 0;

function render(route) {
  element("query").textContent = route.query;
  element("capabilities").textContent = route.capabilities.join(", ") || "None";
  element("selected-count").textContent = route.selected.length;
  element("used-tokens").textContent = number.format(route.used_tokens);
  element("remaining").textContent = number.format(route.budget - route.used_tokens);
  element("proof").textContent = route.strategy === "greedy" ? "Greedy"
    : route.optimal_within_shortlist ? "Proven optimal within shortlist" : "Search limit reached";
  const percent = route.budget ? Math.round(100 * route.used_tokens / route.budget) : 0;
  element("usage").setAttribute("aria-valuenow", percent);
  element("usage-fill").style.width = percent + "%";
  element("load-order").textContent = route.selected.length
    ? "Load order: " + route.selected.join(" → ") : "Load order: no skills selected";
  const rows = route.ranking.map(skill => {
    const row = document.createElement("tr");
    if (skill.status === "selected") row.className = "selected";
    const reason = skill.missing.length ? "Needs " + skill.missing.join(", ") : skill.status;
    const values = [skill.id, skill.score.toFixed(3), number.format(skill.tokens), reason];
    for (const value of values) {
      const cell = row.insertCell();
      cell.textContent = value;
    }
    row.cells[3].className = "decision";
    if (skill.depends_on.length) row.cells[0].title = "Dependencies: " + skill.depends_on.join(", ");
    return row;
  });
  element("ranking").replaceChildren(...rows);
}

async function update() {
  const request = ++currentRequest;
  const [scenario, method, selector, budgetText] = controls.map(control => control.value);
  const budget = Number(budgetText);
  element("budget-value").value = number.format(budget) + " tokens";
  element("status").textContent = "Calculating route…";
  try {
    const response = await fetch("/api/route", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({scenario, method, selector, budget})
    });
    const data = await response.json();
    if (request !== currentRequest) return;
    if (!response.ok) throw new Error(data.error);
    render(data);
    element("status").textContent = "";
  } catch (error) {
    if (request === currentRequest) element("status").textContent = "Route failed: " + error.message;
  }
}
for (const control of controls) control.addEventListener("input", update);
update();
