const state = {
  isPL: 1,
  teams: [],
};

const elements = {};

document.addEventListener("DOMContentLoaded", async () => {
  cacheElements();
  bindLeagueButtons();
  bindSliders();
  elements.predictButton.addEventListener("click", runPrediction);

  try {
    await loadTeams();
    await Promise.all([
      loadTeamStats(elements.homeTeam.value, "home"),
      loadTeamStats(elements.awayTeam.value, "away"),
    ]);
  } catch (error) {
    showError(error.message);
  }
});

function cacheElements() {
  [
    "homeTeam",
    "awayTeam",
    "homeStatsTitle",
    "awayStatsTitle",
    "homeElo",
    "homeForm",
    "homeAtk",
    "homeDef",
    "awayElo",
    "awayForm",
    "awayAtk",
    "awayDef",
    "homeEloVal",
    "homeFormVal",
    "homeAtkVal",
    "homeDefVal",
    "awayEloVal",
    "awayFormVal",
    "awayAtkVal",
    "awayDefVal",
    "predictButton",
    "statusBadge",
    "errorMsg",
    "emptyState",
    "results",
    "predLabel",
    "confidenceLine",
    "xgHome",
    "xgAway",
    "probHomeLabel",
    "probAwayLabel",
    "pctHome",
    "pctDraw",
    "pctAway",
    "barHome",
    "barDraw",
    "barAway",
    "scoreHome",
    "scoreAway",
    "scoreProb",
    "scoreNames",
    "xgEdge",
    "xgEdgeDetail",
    "xgbHome",
    "xgbDraw",
    "xgbAway",
    "poissonHome",
    "poissonDraw",
    "poissonAway",
    "blendHome",
    "blendDraw",
    "blendAway",
    "scoreMatrix",
  ].forEach((id) => {
    elements[id] = document.getElementById(id);
  });
}

function bindLeagueButtons() {
  document.querySelectorAll(".league-btn").forEach((button) => {
    button.addEventListener("click", () => {
      state.isPL = Number(button.dataset.league);
      document.querySelectorAll(".league-btn").forEach((item) => {
        item.classList.toggle("active", item === button);
      });
    });
  });
}

function bindSliders() {
  const specs = [
    ["homeElo", "homeEloVal", 0],
    ["homeForm", "homeFormVal", 0],
    ["homeAtk", "homeAtkVal", 2],
    ["homeDef", "homeDefVal", 2],
    ["awayElo", "awayEloVal", 0],
    ["awayForm", "awayFormVal", 0],
    ["awayAtk", "awayAtkVal", 2],
    ["awayDef", "awayDefVal", 2],
  ];

  specs.forEach(([inputId, outputId, decimals]) => {
    const input = elements[inputId];
    const output = elements[outputId];
    input.addEventListener("input", () => {
      output.textContent = decimals ? Number(input.value).toFixed(decimals) : input.value;
    });
  });
}

async function loadTeams() {
  const response = await fetch("/api/teams");
  if (!response.ok) {
    throw new Error("Could not load team list.");
  }

  const data = await response.json();
  state.teams = Array.isArray(data.teams) ? data.teams : [];
  if (!state.teams.length) {
    throw new Error("No teams are available.");
  }

  populateTeamSelects(state.teams);
  updateTitles();

  elements.homeTeam.addEventListener("change", async () => {
    if (elements.homeTeam.value === elements.awayTeam.value) {
      elements.awayTeam.value = nextDifferentTeam(elements.homeTeam.value);
    }
    updateTitles();
    await loadTeamStats(elements.homeTeam.value, "home");
  });

  elements.awayTeam.addEventListener("change", async () => {
    if (elements.awayTeam.value === elements.homeTeam.value) {
      elements.homeTeam.value = nextDifferentTeam(elements.awayTeam.value);
      await loadTeamStats(elements.homeTeam.value, "home");
    }
    updateTitles();
    await loadTeamStats(elements.awayTeam.value, "away");
  });
}

function populateTeamSelects(teams) {
  const homeDefault = preferredTeam(teams, ["Arsenal", "Liverpool", teams[0]]);
  const awayDefault = preferredTeam(teams, ["Man City", "Chelsea", teams[1] || teams[0]], homeDefault);

  const options = teams.map((team) => `<option value="${escapeHtml(team)}">${escapeHtml(team)}</option>`).join("");
  elements.homeTeam.innerHTML = options;
  elements.awayTeam.innerHTML = options;
  elements.homeTeam.value = homeDefault;
  elements.awayTeam.value = awayDefault;
}

function preferredTeam(teams, candidates, exclude = "") {
  return candidates.find((team) => teams.includes(team) && team !== exclude) || teams.find((team) => team !== exclude) || teams[0];
}

function nextDifferentTeam(current) {
  return state.teams.find((team) => team !== current) || current;
}

function updateTitles() {
  elements.homeStatsTitle.textContent = `${elements.homeTeam.value} profile`;
  elements.awayStatsTitle.textContent = `${elements.awayTeam.value} profile`;
}

async function loadTeamStats(team, side) {
  const response = await fetch(`/api/team-stats/${encodeURIComponent(team)}`);
  if (!response.ok) {
    throw new Error(`Could not load stats for ${team}.`);
  }

  const stats = await response.json();
  const prefix = side === "home" ? "home" : "away";
  setSliderValue(`${prefix}Elo`, stats.elo, 0);
  setSliderValue(`${prefix}Form`, stats.form, 0);
  setSliderValue(`${prefix}Atk`, stats.attack, 2);
  setSliderValue(`${prefix}Def`, stats.defence, 2);
}

function setSliderValue(id, value, decimals) {
  const input = elements[id];
  const output = elements[`${id}Val`];
  input.value = value;
  output.textContent = decimals ? Number(value).toFixed(decimals) : value;
}

async function runPrediction() {
  hideError();

  if (elements.homeTeam.value === elements.awayTeam.value) {
    showError("Choose two different teams.");
    return;
  }

  const payload = {
    home_team: elements.homeTeam.value,
    away_team: elements.awayTeam.value,
    home_elo: Number(elements.homeElo.value),
    away_elo: Number(elements.awayElo.value),
    home_form: Number(elements.homeForm.value),
    away_form: Number(elements.awayForm.value),
    home_attack: Number(elements.homeAtk.value),
    home_defence: Number(elements.homeDef.value),
    away_attack: Number(elements.awayAtk.value),
    away_defence: Number(elements.awayDef.value),
    h2h_home_win_rate: 0.5,
    is_pl: state.isPL,
  };

  setLoading(true);

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Prediction failed.");
    }

    renderResults(data.result);
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false);
  }
}

function setLoading(isLoading) {
  elements.predictButton.disabled = isLoading;
  elements.predictButton.textContent = isLoading ? "Running..." : "Run Forecast";
  elements.statusBadge.textContent = isLoading ? "Calling model" : "Ready";
}

function renderResults(result) {
  const blended = result.blended_probs;
  const poisson = result.outcome_probs;
  const xgb = result.xgb_probs;
  const mostLikelyScore = result.most_likely_score;

  elements.emptyState.classList.add("hidden");
  elements.results.classList.remove("hidden");
  elements.statusBadge.textContent = "Forecast ready";

  elements.predLabel.textContent = result.prediction;

  const strongest = Math.max(blended.home_win, blended.draw, blended.away_win);
  elements.confidenceLine.textContent = `Confidence ${toPct(strongest)} across the blended model.`;

  elements.xgHome.textContent = `${result.home_team} ${Number(result.xg_home).toFixed(2)}`;
  elements.xgAway.textContent = `${Number(result.xg_away).toFixed(2)} ${result.away_team}`;

  setProbabilityRow(result.home_team, blended.home_win, elements.barHome, elements.pctHome, elements.probHomeLabel);
  setProbabilityRow("Draw", blended.draw, elements.barDraw, elements.pctDraw, null);
  setProbabilityRow(result.away_team, blended.away_win, elements.barAway, elements.pctAway, elements.probAwayLabel);

  elements.scoreHome.textContent = mostLikelyScore.home;
  elements.scoreAway.textContent = mostLikelyScore.away;
  elements.scoreProb.textContent = toPct(mostLikelyScore.probability);
  elements.scoreNames.textContent = `${result.home_team} vs ${result.away_team}`;

  const xgGap = Number(result.xg_home) - Number(result.xg_away);
  elements.xgEdge.textContent =
    Math.abs(xgGap) < 0.15 ? "Level" : xgGap > 0 ? `${result.home_team} edge` : `${result.away_team} edge`;
  elements.xgEdgeDetail.textContent = `Expected goals gap ${xgGap >= 0 ? "+" : ""}${xgGap.toFixed(2)}.`;

  elements.xgbHome.textContent = toPct(xgb.home_win);
  elements.xgbDraw.textContent = toPct(xgb.draw);
  elements.xgbAway.textContent = toPct(xgb.away_win);

  elements.poissonHome.textContent = toPct(poisson.home_win);
  elements.poissonDraw.textContent = toPct(poisson.draw);
  elements.poissonAway.textContent = toPct(poisson.away_win);

  elements.blendHome.textContent = toPct(blended.home_win);
  elements.blendDraw.textContent = toPct(blended.draw);
  elements.blendAway.textContent = toPct(blended.away_win);

  renderMatrix(result.score_matrix);
}

function setProbabilityRow(label, value, bar, pctEl, labelEl) {
  if (labelEl) {
    labelEl.textContent = label;
  }
  bar.style.width = `${Math.max(0, Math.min(100, value * 100))}%`;
  pctEl.textContent = toPct(value);
}

function renderMatrix(matrix) {
  const maxProbability = Math.max(...matrix.flat());
  let html = "<thead><tr><th>H / A</th>";

  for (let awayGoals = 0; awayGoals < matrix[0].length; awayGoals += 1) {
    html += `<th>${awayGoals}</th>`;
  }

  html += "</tr></thead><tbody>";

  for (let homeGoals = 0; homeGoals < matrix.length; homeGoals += 1) {
    html += `<tr><th>${homeGoals}</th>`;
    for (let awayGoals = 0; awayGoals < matrix[homeGoals].length; awayGoals += 1) {
      const probability = matrix[homeGoals][awayGoals];
      const strength = maxProbability ? probability / maxProbability : 0;
      const lightness = 95 - strength * 48;
      const bg = `hsl(${148 - strength * 22} 58% ${lightness}%)`;
      const fg = strength > 0.55 ? "#f9f6ef" : "#18322d";
      html += `<td style="background:${bg};color:${fg};">${toPct(probability)}</td>`;
    }
    html += "</tr>";
  }

  html += "</tbody>";
  elements.scoreMatrix.innerHTML = html;
}

function showError(message) {
  elements.errorMsg.textContent = message;
  elements.errorMsg.classList.remove("hidden");
  elements.statusBadge.textContent = "Action needed";
}

function hideError() {
  elements.errorMsg.textContent = "";
  elements.errorMsg.classList.add("hidden");
}

function toPct(value) {
  return `${(Number(value) * 100).toFixed(1)}%`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}
