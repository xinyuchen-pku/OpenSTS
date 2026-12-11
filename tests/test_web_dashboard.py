"""Exercise the real HTTP handler with in-memory requests and isolated run files."""

from html.parser import HTMLParser
from http.client import HTTPResponse
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
from time import time

import pytest

from opensts.viz.web import server


def jsonl(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def request(dashboard, target):
    output = BytesIO()
    handler = server.DashboardHandler.__new__(server.DashboardHandler)
    handler.dashboard = dashboard
    handler.client_address = ("127.0.0.1", 0)
    handler.rfile = BytesIO(f"GET {target} HTTP/1.0\r\nHost: localhost\r\n\r\n".encode())
    handler.wfile = output
    handler.handle_one_request()

    class Socket:
        def makefile(self, mode):
            return BytesIO(output.getvalue())

    response = HTTPResponse(Socket())
    response.begin()
    return response.status, response.headers, response.read()


def get_json(dashboard, target):
    code, headers, body = request(dashboard, target)
    assert code == 200
    assert headers.get_content_type() == "application/json"
    assert headers["Cache-Control"] == "no-store"
    return json.loads(body)


@pytest.fixture
def experiment(tmp_path):
    a = tmp_path / "arm_a_baseline"
    b = tmp_path / "arm_b_inc1"
    a.mkdir()
    b.mkdir()
    jsonl(a / "metrics.jsonl", {"step": 50_000_000, "sps": 500}, {
        "step": 100_000_000, "sps": 1000, "t_collect": 1.25, "t_prep": 0.2, "t_ppo": 0.5,
        "loss_pi": -0.1, "loss_v": 0.15, "entropy": 1.1, "approx_kl": 0.001, "clip_frac": 0.3,
        "lag": 0.25, "stale_steps": 12, "win_rate": 0.99,
    })
    jsonl(a / "eval.jsonl", {
        "step": 80_000_000, "seeds": [1, 2, 3, 4, 5, 6, 70],
        "wins": [True, False, False, False, False, False, True], "floors": [20, 4, 8, 9, 10, 2, 20],
        "win_rate": 2 / 7, "floor_mean": 73 / 7, "reach_act2": 0.4, "reach_act3": 0.2,
    })
    (a / "status.json").write_text(json.dumps({"state": "running", "target_steps": 1_000_000_000}))
    jsonl(a / "hardware.jsonl", {"cpu_pct": 25, "gpus": [{"name": "GPU 0", "util_pct": 90,
          "memory_used_mb": 8000, "memory_total_mb": 24000}], "cpu_load": [2.5, 2, 1]})
    (a / "checkpoints" / "step-50000000").mkdir(parents=True)
    (a / "checkpoints" / "step-100000000").mkdir()
    (a / "checkpoints" / ".incomplete").mkdir()
    (a / "checkpoints" / "readme.txt").write_text("Run metadata")
    (a / "checkpoints" / "latest").symlink_to("step-100000000")
    jsonl(b / "telemetry.jsonl", {"kind": "metrics", "steps": 60_000_000, "accepted_sps": 1000}, {
        "kind": "metrics", "steps": 120_000_000, "accepted_sps": 2000, "t_collect": 1.1,
        "t_prep": 0.2, "t_learn": 0.3, "policy_loss": -0.2, "value_loss": 0.4,
        "failure_pool_size": 241, "failure_restarts": 80, "failure_restart_win_rate": 0.35,
        "mean_lag": 0.5, "stale_rows": 7,
    }, {
        "kind": "eval", "steps": 85_000_000, "eval_seeds": [5, 4, 3, 2, 1, 6, 99],
        "wins": [True, True, True, True, True, False, True], "floors": [20, 20, 20, 20, 20, 3, 20],
        "mean_floor": 123 / 7, "reach_act2": 0.95, "reach_act3": 0.75,
        "encounters": {f"act{act}": {"elite": {"win_rate": 0.6}, "boss": 0.7} for act in range(1, 4)},
    }, {"kind": "decision", "steps": 10**10, "win_rate": 1})
    (b / "run.json").write_text('{"steps": 500000000}')
    (b / "fixture-step-00120000000.pt").write_bytes(b"checkpoint fixture")
    (b / "latest.pt").symlink_to("fixture-step-00120000000.pt")
    return tmp_path


def test_overview_and_paired_statistics(experiment):
    dashboard = server.Dashboard(experiment, title="Fixture monitor")
    before = {path: path.read_bytes() for path in experiment.rglob("*") if path.is_file()}
    overview = get_json(dashboard, "/api/overview")
    assert overview["title"] == "Fixture monitor"
    assert isinstance(overview["updated_at"], float)
    a, b = overview["arms"]
    assert a["name"] == "arm_a_baseline" and b["name"] == "arm_b_inc1"
    assert a["step"] == 100_000_000 and b["step"] == 120_000_000
    assert (a["target_steps"], b["target_steps"]) == (1_000_000_000, 500_000_000)
    assert (a["progress_pct"], b["progress_pct"]) == (10, 24)
    assert (a["sps"], a["median_sps"], b["sps"], b["median_sps"]) == (1000, 750, 2000, 1500)
    assert [a[key] for key in ("eta_seconds", "eta_0_5b_seconds", "eta_1_0b_seconds", "eta_4_0b_seconds")] == [
        900_000, 400_000, 900_000, 3_900_000,
    ]
    assert b["eta_seconds"] == 190_000
    assert (a["status"], b["status"]) == ("Running", "Running")
    assert (a["checkpoint_count"], a["checkpoint_directory_count"], b["checkpoint_count"]) == (2, 2, 1)
    assert (a["win_rate"], b["win_rate"], a["floor_mean"], b["floor_mean"]) == (2 / 7, 6 / 7, 73 / 7, 123 / 7)
    assert (b["reach_act2"], b["reach_act3"]) == (0.95, 0.75)
    assert (b["t_collect"], b["t_prep"], b["t_ppo"], b["lag"], b["stale_steps"]) == (1.1, 0.2, 0.3, 0.5, 7)
    assert [b[key] for key in ("failure_pool_size", "failure_restarts", "failure_restart_win_rate")] == [241, 80, 0.35]
    assert a["hardware"] == {"cpu_load": 2.5, "cpu_util_pct": 25, "gpus": [
        {"name": "GPU 0", "util_pct": 90, "vram_used_mb": 8000, "vram_total_mb": 24000},
    ]}
    assert b["hardware"] is None
    paired = overview["comparison"]
    assert paired["eval_step_a"] == 80_000_000 and paired["eval_step_b"] == 85_000_000
    assert [paired[key] for key in ("matched_seeds", "a_only", "b_only", "both_win", "both_lose")] == [6, 0, 4, 1, 1]
    assert paired["a_win_rate"] == 1 / 6
    assert paired["b_win_rate"] == 5 / 6
    assert paired["win_rate_diff"] == 4 / 6
    assert paired["mcnemar_p_value"] == pytest.approx(0.125)
    assert paired["win_rate_ci_95"] == pytest.approx([1 / 3, 1])
    assert before == {path: path.read_bytes() for path in experiment.rglob("*") if path.is_file()}


def test_series_sparsity_spikes_and_limit(experiment):
    dashboard = server.Dashboard(experiment)
    path = experiment / "arm_a_baseline" / "metrics.jsonl"
    with path.open("a") as stream:
        for i in range(1, 10):
            stream.write(json.dumps({"step": 100_000_000 + i, "sps": 9000 if i == 4 else 1200}) + "\n")
    result = get_json(dashboard, "/api/series?max_points=4")
    assert result["max_points"] == 4
    a, b = [arm["series"] for arm in result["arms"]]
    assert set(a) == set(server.SERIES_FIELDS)
    assert all(len(points) <= 4 for points in a.values())
    assert a["sps"] == [[50_000_000, 500], [100_000_000, 1000], [100_000_004, 9000], [100_000_009, 1200]]
    assert a["win_rate"] == [[80_000_000, 2 / 7]]
    assert (b["loss_pi"], b["loss_v"], b["t_ppo"]) == (
        [[120_000_000, -0.2]], [[120_000_000, 0.4]], [[120_000_000, 0.3]],
    )
    for act in range(1, 4):
        assert b[f"act{act}_elite_win_rate"] == [[85_000_000, 0.6]]
        assert b[f"act{act}_boss_win_rate"] == [[85_000_000, 0.7]]
    assert get_json(dashboard, "/api/series?max_points=1")["arms"][0]["series"]["sps"] == [[100_000_009, 1200]]
    assert request(dashboard, "/api/series?max_points=oops")[0] == 400
    assert get_json(dashboard, "/api/health") == {"ok": True}
    assert request(dashboard, "/../server.py")[0] == 404


@pytest.mark.parametrize("path", ["/coop", "/coop/"])
def test_coop_routes(tmp_path, path):
    status, headers, body = request(server.Dashboard(tmp_path), path)
    assert status == 200
    assert headers["Cache-Control"] == "no-cache"
    assert headers.get_content_type() == "text/html"
    assert b'http-equiv="refresh" content="0; url=/#coop"' in body
    assert b'href="/#coop"' in body


def test_coop_summary_and_series_keep_training_and_eval_separate(tmp_path):
    duo = tmp_path / "duo"
    solo = tmp_path / "solo"
    duo.mkdir()
    solo.mkdir()
    (duo / "config.json").write_text('{"binary":{"players":2}}')
    (solo / "config.json").write_text('{"binary":{"players":1}}')
    coop_eval = {
        "coop_both_alive_win_rate": 0.5, "coop_single_survivor_win_rate": 0.25,
        "coop_p0_alive_rate": 0.75, "coop_p1_alive_rate": 0.5, "coop_p0_hp_frac": 0.55,
        "coop_p1_hp_frac": 0.35, "coop_team_hp_frac": 0.45, "coop_p0_deck": 22, "coop_p1_deck": 31,
        "coop_p0_gold": 90, "coop_p1_gold": 32, "coop_p0_deaths_mean": 0.5, "coop_p1_deaths_mean": 1.25,
        "coop_revives_mean": 1.5, "coop_p0_turns_mean": 51.5, "coop_p1_turns_mean": 48,
        "coop_combats_both_alive_rate": 0.8, "coop_combats_single_survivor_rate": 0.15,
    }
    coop_train = {key: value / 2 for key, value in coop_eval.items() if not key.endswith("_gold")}
    train = {**coop_train, "run_win_rate": 0.41, "run_floor_mean": 20.5, "entropy": 0.72,
             "approx_kl": 0.0012, "sps": 6500}
    evaluation = {**coop_eval, "win_rate": 0.75, "floor_mean": 39, "reach_act2": 0.9, "reach_act3": 0.8}
    episodes = [{"seed": index, "win": index % 4 != 3, "floor": 43, "act": 3, "coop": {
        "p0_alive": index % 4 != 3, "p1_alive": index % 4 < 2, "revives": 1,
        "p0_deaths": 1, "p1_deaths": 0, "p0_hp": 27, "p1_hp": 14,
    }} for index in range(40)]
    episodes.append({"seed": "missing-player-result", "win": True, "floor": 43, "act": 3,
                     "p0_alive": 1, "revives": 0, "p0_deaths": 0})
    jsonl(duo / "metrics.jsonl", {"step": 100, "version": 4, **train})
    jsonl(duo / "eval.jsonl", {"step": 50, "version": 2, "seed_results": episodes[:1]},
          {"step": 100, "version": 4, "coop_episodes": 41, "seed_results": episodes, **evaluation})
    jsonl(solo / "metrics.jsonl", {"step": 100, "sps": 500})
    jsonl(solo / "eval.jsonl", {"step": 100, "win_rate": 0.25, "seed_results": [{"seed": 1, "win": True, "floor": 40}]})
    dashboard = server.Dashboard(tmp_path)
    co, single = get_json(dashboard, "/api/overview")["arms"]
    assert co["is_coop"] is True and single["is_coop"] is False
    assert {key: co[key] for key in evaluation} == evaluation
    assert {key: co[f"train_{key}" if key in coop_train else key] for key in train} == train
    assert (co["train_step"], co["train_version"], co["eval_step"], co["eval_version"]) == (100, 4, 100, 4)
    seeds = co["latest_eval_seed_coop"]
    assert [seeds[k] for k in ("total", "wins", "both_alive_wins", "single_survivor_wins")] == [41, 31, 20, 10]
    assert len(seeds["seeds"]) == 24
    assert seeds["seeds"][2] == {"seed": 2, "win": True, "floor": 43, "p0_alive": True, "p1_alive": False,
                                 "revives": 1, "p0_deaths": 1, "p1_deaths": 0}
    assert all("seed_coop" not in row and "seed_results" not in row for row in co["eval_history"])
    assert single["latest_eval_seed_coop"] is None
    co, single = get_json(dashboard, "/api/series")["arms"]
    assert co["is_coop"] is True and single["is_coop"] is False
    for stream, metrics in (("train", train), ("eval", evaluation)):
        fields = co["chart_series"][stream]
        assert {key: fields[key][-1] for key in metrics} == {
            key: [100, value, 4, None] for key, value in metrics.items()
        }
    assert not any(key.startswith("coop_") for fields in single["chart_series"].values() for key in fields)


@pytest.mark.parametrize(("name", "config", "stream", "latest", "expected"), [
    ("duo", {"players": 2}, "metrics", {}, True),
    ("duo", {}, "metrics", {"coop_episodes": 3}, True),
    ("duo", {}, "eval", {"coop_both_alive_win_rate": 0}, True),
    ("Policy-CoOp", {}, "metrics", {}, True),
    ("Policy-2P", {}, "metrics", {}, True),
    ("solo", {"players": 1}, "eval", {"coop_episodes": 0, "coop_both_alive_win_rate": None}, False),
])
def test_coop_detection_uses_config_latest_records_or_name(tmp_path, name, config, stream, latest, expected):
    run = tmp_path / name
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"config": config}))
    jsonl(run / f"{stream}.jsonl", {"step": 1, "coop_episodes": 1}, {"step": 2, **latest})
    dashboard = server.Dashboard(tmp_path)
    for endpoint in ("overview", "series"):
        assert get_json(dashboard, f"/api/{endpoint}")["arms"][0]["is_coop"] is expected


def test_startup_partial_append_and_native_opensts(tmp_path):
    path = tmp_path / "custom"
    dashboard = server.Dashboard(tmp_path, [("Native run", path)])
    empty = get_json(dashboard, "/api/overview")
    assert empty["comparison"] is None
    assert empty["arms"][0]["name"] == "Native run"
    assert [empty["arms"][0][key] for key in ("status", "step", "sps", "checkpoint_count", "eta_0_5b_seconds")] == [
        "Starting", None, None, 0, None,
    ]
    path.mkdir()
    (path / "status.json").write_text('{"status":')
    (path / "hardware.jsonl").touch()
    telemetry = path / "events.jsonl"
    telemetry.write_text('{"kind":"bad"}\n{"kind":"metrics","steps":')
    assert not any(get_json(dashboard, "/api/series")["arms"][0]["series"].values())
    with telemetry.open("a") as stream:
        stream.write('40,"accepted_sps":10,"t_learn":2}\n{"kind":"eval","steps":40,"mean_floor":5,"win_rate":0.3}\n')
    (path / "run.json").write_text('{"steps": 40}')
    run = get_json(dashboard, "/api/overview")["arms"][0]
    assert [run[key] for key in ("step", "t_ppo", "status", "eta_seconds", "win_rate", "floor_mean")] == [40, 2, "Idle", 0, 0.3, 5]
    assert get_json(server.Dashboard(path), "/api/overview")["arms"][0]["name"] == "custom"
    assert get_json(dashboard, "/api/series")["arms"][0]["series"]["sps"] == [[40, 10]]


def test_paired_requires_matching_unique_seed_ids_and_modes(experiment):
    dashboard = server.Dashboard(experiment)
    a = experiment / "arm_a_baseline" / "eval.jsonl"
    b = experiment / "arm_b_inc1" / "eval.jsonl"
    jsonl(a, {"step": 100, "seeds": [1, 1, 2], "wins": [0, 1, 1], "floors": [1, 2, 3], "mode": "greedy"})
    jsonl(b, {"step": 100_000_000, "wins": {"1": 1, "2": 1}, "floors": {"1": 2, "2": 3}, "mode": "greedy"})
    paired = get_json(dashboard, "/api/overview")["comparison"]
    assert (paired["matched_seeds"], paired["both_win"], paired["mcnemar_p_value"]) == (1, 1, 1)
    assert paired["win_rate_ci_95"] == [0, 0]
    jsonl(a, {"step": 100, "seeds": [2], "wins": [0], "floors": [1], "mode": "sample"})
    assert get_json(dashboard, "/api/overview")["comparison"] is None
    jsonl(a, {"step": 100, "wins": [0], "floors": [1]})
    assert get_json(dashboard, "/api/overview")["comparison"] is None


def test_static_assets_are_served_and_javascript_parses_when_node_is_available(tmp_path):
    class Assets(HTMLParser):
        def __init__(self):
            super().__init__()
            self.urls = []
            self.inspectors = []
            self.tabs = []

        def handle_starttag(self, tag, attrs):
            values = dict(attrs)
            if tag == "script":
                self.urls.append(values["src"])
            elif tag == "link":
                self.urls.append(values["href"])
            elif tag == "dialog" and values.get("id") == "inspector":
                self.inspectors.append(values["aria-labelledby"])
            elif tag == "a" and "data-tab" in values:
                self.tabs.append((values["data-tab"], values["href"]))

    dashboard = server.Dashboard(tmp_path)
    code, _, body = request(dashboard, "/")
    assert code == 200
    banned = ("sts", "spire", "slay the " "spire", "尖塔", "铁甲" "战士", "iron" "clad",
              "op." "gg", "5090", "pro6000", "/" "physis", "chen" "xinyu", "alpha" "defect", "baidu" "bce")
    html = body.decode()
    assert all(word not in html.replace("OpenSTS", "").casefold() for word in banned)
    assert html.count("OpenSTS Training Hub") == 3
    assert "Multi-Run Overview" in html and "A/B" not in html
    assert 'href="#provenance">Provenance &amp; Settings</a>' in html
    assert get_json(dashboard, "/api/overview")["title"] == "OpenSTS Training Hub"
    assets = Assets()
    assets.feed(body.decode())
    assert sorted(assets.urls) == ["app.js", "style.css"]
    assert assets.inspectors == ["inspector-title"]
    assert assets.tabs == [(tab, f"#{tab}") for tab in ("compare", "coop", "train", "eval", "systems", "runs", "insights", "provenance")]
    assert '<a data-tab="coop" href="#coop">Co-op 2P <span>双人协同训练</span></a>' in html
    for path, mime in (("app.js", "text/javascript"), ("style.css", "text/css")):
        code, headers, body = request(dashboard, f"/{path}")
        assert (code, headers.get_content_type()) == (200, mime)
        assert body
        assert all(word not in body.decode().casefold() for word in banned)
        if path == "app.js":
            assert all(text in body.decode() for text in (
                "coop: renderCoop", "coopChartGroups", "coop_both_alive_win_rate", "coop_single_survivor_win_rate",
                "coop_revives_mean", "coopPlayers(\"turns\"", "svg: true", "Hide all", "Show all",
            ))
    node = shutil.which("node")
    if node:
        script = Path(server.__file__).parent / "static" / "app.js"
        subprocess.run([node, "--check", str(script)], check=True, capture_output=True)


def test_chart_series_visibility():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to exercise chart interactions")
    script = Path(server.__file__).parent / "static" / "app.js"
    javascript = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

class Element extends EventTarget {
  children = [];
  attributes = new Map();
  clientWidth = 360;
  clientHeight = 230;
  value = "";
  open = true;
  classList = { add() {}, remove() {} };
  text = [];
  context = {
    setTransform() {}, clearRect: () => { this.text.length = 0; },
    fillText: (...args) => this.text.push(args),
    measureText: text => ({ width: text.length * 6 }),
    beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, setLineDash() {},
    save() {}, restore() {}, rect() {}, clip() {}, fillRect() {}, strokeRect() {},
  };
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  setAttribute(name, value) { this.attributes.set(name, value); }
  getAttribute(name) { return this.attributes.get(name); }
  getBoundingClientRect() { return { left: 0, top: 0, width: this.clientWidth, height: this.clientHeight }; }
  getContext() { return this.context; }
  setPointerCapture() {}
  querySelectorAll() { return []; }
  closest() { return { open: true }; }
  focus() {}
  fire(type, properties = {}) {
    this.dispatchEvent(Object.assign(new Event(type), properties));
  }
}

const elements = new Map();
const document = new Element();
document.createElement = () => new Element();
document.getElementById = id => {
  if (!elements.has(id)) elements.set(id, new Element());
  return elements.get(id);
};
const window = new Element();
const source = fs.readFileSync(process.argv[1], "utf8");
const startup = source.lastIndexOf("\nconst archiveRoot =");
assert.ok(startup >= 0);
vm.runInNewContext(source.slice(0, startup) + `\n{
  updateExport = renderPage = refresh = () => {};
  bindDashboard();

  const plot = {
    id: "loss", title: "Loss", axisLabel: "Steps", mode: "steps",
    format: String, zoomKey: "loss", hidden: new Set(),
    curves: ["a", "b"].map((id, index) => ({
      id, label: id, tone: "tone-0", dash: [],
      points: [{ x: 1, y: index }, { x: 10, y: index + 1 }],
    })),
  };
  const inline = chartCard(plot);
  plots = [inline];
  filterPlots();

  const parts = box => {
    const [heading, legend, frame] = box.children;
    const tools = heading.children[1];
    const [, toggle, reset, expand] = tools.children;
    assert.equal(tools.className, "chart-tools");
    assert.equal(toggle.className, "toggle-all");
    assert.equal(toggle.type, "button");
    assert.equal(reset.className, "reset-zoom");
    const [canvas, overlay, tooltip] = frame.children;
    return { toggle, expand, legend: legend.children, canvas, overlay, tooltip };
  };
  const check = ({ toggle, legend }, action, pressed) => {
    assert.equal(toggle.textContent, action);
    assert.equal(toggle.getAttribute("aria-label"), action + " series in Loss");
    assert.equal(legend.map(button => button.getAttribute("aria-pressed")).join(","), pressed);
    assert.ok(legend.every(button => button.getAttribute("aria-disabled") !== "true"));
  };
  const card = parts(inline.box);
  check(card, "Hide all", "true,true");
  const pointer = { pointerId: 1, isPrimary: true, button: 0, clientX: 90, clientY: 50 };
  card.canvas.fire("pointerdown", pointer);
  card.canvas.fire("pointermove", { ...pointer, clientX: 140 });
  assert.equal(card.overlay.hidden, false);
  card.toggle.fire("click");
  check(card, "Show all", "false,false");
  assert.equal(card.overlay.hidden, true);
  assert.equal(card.tooltip.hidden, true);
  const hint = "All series hidden — click a legend item or Show all";
  assert.equal(card.canvas.text.length, 1);
  assert.equal(card.canvas.text[0].join("|"), [hint, 180, 115, 344].join("|"));
  assert.equal(drawGraph(new Element(), [], String), null);
  for (const event of ["pointerup", "pointerdown", "pointermove", "click", "dblclick"]) {
    card.canvas.fire(event, pointer);
  }
  card.canvas.fire("keydown", { key: "ArrowRight" });
  assert.equal(zooms.has(plot.zoomKey), false);
  check(card, "Show all", "false,false");

  card.legend[1].fire("click");
  check(card, "Hide all", "false,true");
  card.legend[1].fire("click");
  check(card, "Show all", "false,false");
  card.toggle.fire("click");
  check(card, "Hide all", "true,true");

  assert.equal(card.expand.className, "expand-chart");
  card.toggle.fire("click");
  card.expand.fire("click");
  const dialog = parts(byId("inspector-content").children[0]);
  check(dialog, "Show all", "false,false");
  dialog.toggle.fire("click");
  check(dialog, "Hide all", "true,true");
  dialog.legend[0].fire("click");
  byId("inspector").fire("close");
  check(card, "Hide all", "false,true");
}`, { assert, document, window, Element, clearTimeout, location: { hash: "" } });
"""
    result = subprocess.run([node, "-e", javascript, str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_provenance_routes_and_cli_for_four_named_runs(tmp_path, monkeypatch):
    labels = ["Scalar baseline", "Single-head HL-Gauss", "Dual-head HL-Gauss", "Dual-head with Clip-Higher"]
    runs = []
    for index, name in enumerate(labels):
        run = tmp_path / f"run-{index}"
        run.mkdir()
        (run / "config.json").write_text(json.dumps({"model": {"value_bins": 0 if index == 0 else 51},
                                                      "clip_high": 0.28 if index == 3 else None}))
        runs.append((name, run))
    path = tmp_path / "archive.json"
    supplied = {
        "code_repositories": [{"name": "Training", "commit": "a1" * 20, "path": "."}],
        "hyperparameters": [{"name": name, "config": {"clip_high": 0.28 if index == 3 else None}}
                            for index, name in enumerate(labels)],
        "jobs": [{"run": labels[-1], "job_id": "test-job", "phase": "train", "queue": "test",
                  "gpu_type": "Test GPU", "gpu_count": 4, "wall_clock_seconds": 60, "throughput": "42 steps/s"}],
        "reproduction_commands": [{"name": "Train", "command": "python -m opensts.cli train-sts2 --config train.json"}],
        "changelog": [{"text": "Added the upper clip option", "source": "train.json"}],
    }
    path.write_text(json.dumps(supplied))
    dashboard = None

    class Listener:
        def __init__(self, state, _host, port):
            nonlocal dashboard
            dashboard, self.server_port = state, port

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def serve_forever(self):
            pass

    monkeypatch.setattr(server, "make_server", Listener)
    command = ["--experiment-dir", str(tmp_path), "--provenance", str(path)]
    for name, directory in runs:
        command += ["--arm", f"{name}={directory.name}"]
    server.main(command)
    overview = get_json(dashboard, "/api/overview")
    assert [run["name"] for run in overview["arms"]] == labels
    for route in ("/api/series", "/api/insights", "/api/runs"):
        assert [run["name"] for run in get_json(dashboard, route)["arms"]] == labels
    assert get_json(dashboard, "/api/provenance") == overview["provenance"] == supplied
    for route in ("/provenance", "/provenance.html", "/settings"):
        status, headers, body = request(dashboard, route)
        assert (status, headers.get_content_type(), headers["Cache-Control"]) == (200, "text/html", "no-cache")
        assert b'<a href="/" class="button">Back to OpenSTS Training Hub</a>' in body
        assert b'id="provenance-archive"' in body
    supplied["notes"] = ["Updated archive"]
    path.write_text(json.dumps(supplied))
    assert get_json(dashboard, "/api/provenance") == supplied
    assert get_json(dashboard, "/api/overview")["provenance"] == supplied


def test_provenance_fallback_uses_recorded_config_and_metadata(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({
        "config": {"clip_ratio": 0.2, "model": {"value_bins": 51}},
        "provenance": {"code_repositories": [{"name": "Trainer", "commit": "bb" * 20}],
                       "jobs": [{"job_id": "fixture-train", "phase": "train"}],
                       "reproduction_commands": [{"name": "Train", "command": "python train.py"}]},
    }))
    dashboard = server.Dashboard(tmp_path, [("Distributional critic", tmp_path)])
    archive = get_json(dashboard, "/api/provenance")
    assert archive == get_json(dashboard, "/api/overview")["provenance"]
    assert archive["hyperparameters"] == [{"name": "Distributional critic", "source": "run.json",
                                          "config": {"clip_ratio": 0.2, "model": {"value_bins": 51}}}]
    assert archive["code_repositories"] == [{"name": "Trainer", "commit": "bb" * 20}]
    assert archive["jobs"] == [{"run": "Distributional critic", "job_id": "fixture-train", "phase": "train"}]
    assert archive["reproduction_commands"] == [{"run": "Distributional critic", "name": "Train", "command": "python train.py"}]

    archive_file = tmp_path / "archive.json"
    archive_file.write_text("[]")
    fallback = get_json(server.Dashboard(tmp_path, provenance_path=archive_file), "/api/provenance")
    assert "could not be read as a JSON object" in fallback["notes"][0]
    assert fallback["jobs"][0]["job_id"] == "fixture-train"
    archive_file.write_text("{}")
    assert get_json(server.Dashboard(tmp_path, provenance_path=archive_file), "/api/provenance") == {}


def test_training_and_launcher_hardware_metrics(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "device_list": ["cuda:0", "cuda:1"], "total_steps": 130,
        "model": {"d_model": 128, "n_layers": 4}, "overlap_collect": True,
    }))
    jsonl(tmp_path / "metrics.jsonl",
          {"version": 1, "step": 10, "elapsed_seconds": 12, "time": 120, "sps": 30, "t_ppo": 4},
          {"version": 2, "step": 20, "elapsed_seconds": 18, "time": 130, "sps": 50, "t_ppo": 5,
           "t_checkpoint": 1.2, "optimizer_steps": 40, "overlap_hidden_s": 3},
          {"version": 3, "step": 30, "time": 138, "sps": 90, "t_ppo": 6, "t_ppo_wait": 2})
    gpu = {"index": 3, "util": 68, "mem_used_mb": 8192, "mem_total_mb": 16384, "power_w": 110, "temp_c": 60}
    jsonl(tmp_path / "hardware.jsonl",
          {"time": 120, "step": 10, "gpu_util": 70, "mem_used_gb": 9, "power_w": 120, "temp_c": 66, "gpus": [gpu]},
          {"time": 122, "step": 11, "gpu_util": 10, "mem_used_gb": 8, "power_w": 112, "temp_c": 65,
           "gpus": [gpu | {"util": 10}]},
          {"time": 126, "step": 12, "gpu_util": 75, "mem_used_gb": 10, "power_w": 130, "temp_c": 68, "gpus": [gpu]})
    dashboard = server.Dashboard(tmp_path)
    arm = get_json(dashboard, "/api/overview")["arms"][0]
    assert [arm[key] for key in ("num_gpus", "sps_per_gpu", "t_checkpoint", "dt_version", "elapsed_seconds",
                                 "optimizer_steps", "overlap_hidden_s", "overlap_exposed_s", "target_steps")] == [
        2, 45, 1.2, 8, 30, 40, 4, 2, 130,
    ]
    assert arm["overlap_efficiency"] == pytest.approx(2 / 3)
    assert arm["model_shape"] == {"d_model": 128, "n_layers": 4}
    assert [arm[key] for key in server.HARDWARE_FIELDS] == [75, 10, 130, 68]
    assert arm["gpus"] == [gpu | {"name": "3"}]
    duty = {row["index"]: row for row in arm["gpu_duty"]}
    assert duty[None]["sampled_seconds"] == 6
    assert duty[None]["mean_util_pct"] == 30
    assert duty[3]["low_util_pct"] == pytest.approx(100 * 4 / 6)
    data = get_json(dashboard, "/api/series")["arms"][0]
    fields = data["series"]
    assert fields["sps_per_gpu"] == [[10, 15], [20, 25], [30, 45]]
    assert fields["t_checkpoint"] == [[20, 1.2]]
    assert fields["optimizer_steps"] == [[20, 40]]
    assert fields["dt_version"] == [[20, 6], [30, 8]]
    assert fields["overlap_hidden_s"] == [[20, 3], [30, 4]]
    assert fields["gpu_util"] == [[10, 70], [11, 10], [12, 75]]
    assert fields["mem_used_gb"] == [[10, 9], [11, 8], [12, 10]]
    assert data["chart_series"]["hardware"]["gpu.3.mem_used_gb"][-1] == [12, 8, None, 18 / 3600]


def test_gpu_count_fallback_hardware_rewrite_and_serial_overlap(tmp_path):
    jsonl(tmp_path / "metrics.jsonl", {"step": 10, "sps": 300, "t_ppo": 5})
    jsonl(tmp_path / "hardware.jsonl", {"time": 100, "gpu_util": 30, "mem_used_gb": 1, "power_w": 50, "temp_c": 60})
    dashboard = server.Dashboard(tmp_path)
    arm = get_json(dashboard, "/api/overview")["arms"][0]
    assert [arm[key] for key in ("num_gpus", "sps_per_gpu", "overlap_efficiency", "gpu_util", "mem_used_gb", "gpus")] == [
        None, None, None, 30, 1, [],
    ]
    jsonl(tmp_path / "hardware.jsonl", {"time": 110, "gpus": [{"index": i, "util": 50 + 10 * i,
           "mem_used_mb": 2048} for i in range(3)]})
    arm = get_json(dashboard, "/api/overview")["arms"][0]
    assert [arm[key] for key in ("num_gpus", "sps_per_gpu", "gpu_util", "mem_used_gb")] == [3, 100, 60, 6]
    (tmp_path / "config.json").write_text('{"trainer":{"devices":"0,1","overlap_collect":false}}')
    arm = get_json(dashboard, "/api/overview")["arms"][0]
    assert [arm[key] for key in ("num_gpus", "sps_per_gpu", "overlap_hidden_s", "overlap_exposed_s", "overlap_efficiency")] == [
        2, 150, 0, 5, 0,
    ]
    assert get_json(dashboard, "/api/series")["arms"][0]["series"]["sps_per_gpu"] == [[10, 150]]


def test_overlap_from_version_interval_when_collection_overlaps(tmp_path):
    (tmp_path / "config.json").write_text('{"overlap_collect": true}')
    base = {"t_collect": 6, "t_ppo": 8}
    jsonl(tmp_path / "metrics.jsonl",
          base | {"step": 10, "version": 1, "elapsed_seconds": 10},
          base | {"step": 20, "version": 2, "elapsed_seconds": 13},
          base | {"step": 30, "version": 3, "dt_version": 20, "t_collect": 0},
          base | {"step": 40, "version": 4, "dt_version": 12, "t_prefetch_wait": 0, "t_prefetch_produce": 9},
          {"step": 50, "version": 5, "dt_version": 12, "t_ppo": 8},
          base | {"step": 60, "version": 6, "dt_version": 12, "t_ppo": 0},
          base | {"step": 70, "version": 7, "dt_version": 13, "t_prep": 2, "t_checkpoint": 1})
    dashboard = server.Dashboard(tmp_path)
    overview = get_json(dashboard, "/api/overview")["arms"][0]
    data = get_json(dashboard, "/api/series")["arms"][0]
    for key, samples in {
        "overlap_hidden_s": [[20, 0], [30, 8], [70, 4]],
        "overlap_efficiency": [[20, 0], [30, 1], [70, 0.5]],
        "overlap_exposed_s": [[20, 8], [30, 0], [70, 4]],
    }.items():
        assert data["series"][key] == samples
        assert [point[:2] for point in data["chart_series"]["train"][key]] == samples
        assert overview[key] == samples[-1][1]
    assert [20, 3] in data["series"]["dt_version"]


def test_zero_indexed_eval_uses_seed_results_for_floor_and_milestone_metrics(tmp_path):
    floors = [15, 16, 17, 18, 33, 34, 35, 40]
    acts = [0, 0, 1, 0, 1, 2, 1, 2]
    episodes = [{"seed": i, "floor": floor, "act": act, "win": i == 7, "stuck": i in (1, 4)}
                for i, (floor, act) in enumerate(zip(floors, acts))]
    jsonl(tmp_path / "eval.jsonl", {
        "version": 1, "step": 100, "seed_results": episodes[::-1], "reach_act2": 0,
        "floor_median": 1, "floor_p90": 2, "floor_max": 3, "runs": 30, "episodes": 31, "stuck": 0,
        "reach_act1_boss": 0, "reach_act2_boss": 0,
    })
    dashboard = server.Dashboard(tmp_path)
    overview = get_json(dashboard, "/api/overview")["arms"][0]
    data = get_json(dashboard, "/api/series")["arms"][0]
    for key, expected in {
        "floor_median": 25.5, "floor_p90": 36.5, "floor_max": 40, "runs": 8, "stuck": 2,
        "reach_act1_boss": 7 / 8, "reach_act2": 6 / 8, "reach_act2_boss": 4 / 8, "reach_act3": 3 / 8,
    }.items():
        assert overview[key] == pytest.approx(expected)
        assert overview["eval_history"][0][key] == pytest.approx(expected)
        assert data["series"][key][0] == pytest.approx([100, expected])
        assert data["chart_series"]["eval"][key][0][:3] == pytest.approx([100, expected, 1])
    assert (overview["eval_history"][0]["episodes"], overview["eval_history"][0]["win_count"]) == (8, 1)


@pytest.mark.parametrize(("episodes", "logged", "expected"), [
    ([{"act": 1, "floor": 18}, {"act": 2, "floor": 34}], {"reach_act3": 0}, (1, 0.5)),
    ([{"act": 1, "floor": 18}, {"act": 2, "floor": 34}], {"reach_act3": 0.75}, (1, 0.75)),
    ([{"act": 1, "floor": 17}, {"act": 2, "floor": 30}, {"act": 3, "floor": 34}], {}, (2 / 3, 1 / 3)),
    ([{"act": 1, "floor": 17}, {"act": 2, "floor": 30}, {"act": 3, "floor": 34}], {"reach_act2": 0}, (0, 1 / 3)),
])
def test_eval_act_index_detection_preserves_one_indexed_and_logged_rates(tmp_path, episodes, logged, expected):
    jsonl(tmp_path / "eval.jsonl", {"step": 10, "seed_results": episodes} | logged)
    arm = get_json(server.Dashboard(tmp_path), "/api/overview")["arms"][0]
    assert (arm["reach_act2"], arm["reach_act3"]) == pytest.approx(expected)


def test_extended_train_metrics_are_exposed_separately_from_eval(tmp_path):
    jsonl(tmp_path / "metrics.jsonl", {
        "step": 100, "version": 1, "run_floors": [20, 10, 30], "run_episodes": 3, "combat_episodes": 7, "stuck": 1,
        "actual_bosses": [[3, 4], [1, 4], [0, 3]], "boss_wins": [2, 3, 4], "boss_n": [8, 6, 5],
        "act1_monster": [4, 5], "act2_monster": [3, 5], "act3_monster": [2, 5],
        "act1_elite": [1, 4], "act2_elite": [2, 4], "act3_elite": [3, 4],
        "deaths": {"Monster": 4, "Elite": 2, "Boss": 1},
        "actions": {"CARD_REWARD": 7, "SHOP": 5, "EVENT": 3, "REST_SITE": 0, "MAP": 6, "REWARDS": 4},
        "health": {"grad_norm": 3.25, "grad_clip_frac": 0.125, "ev": {"macro": -0.15}},
        "loss_v_macro": 0.6, "entropy_macro": 0.4, "run_return": -2.2, "hp_delta": -7.5,
        "lr_now": 0.0003, "muon_lr": 0.02, "epochs": 2, "admitted": 12, "stale_steps": 4,
    }, {"step": 200, "version": 2, "act3_monster": [0, 0], "actual_bosses": [[0, 0]],
        "boss_n": [0], "boss_wins": [0], "grad_norm": 4, "grad_clip": 0, "stale_frac": 0.1})
    jsonl(tmp_path / "eval.jsonl", {"step": 100, "version": 1, "floor_p90": 99, "stuck": 9})
    dashboard = server.Dashboard(tmp_path)
    overview = get_json(dashboard, "/api/overview")["arms"][0]
    data = get_json(dashboard, "/api/series")["arms"][0]
    for key, expected in {
        "floor_p90": 28, "run_floor_max": 30, "run_episodes": 3, "combat_episodes": 7, "stuck": 1,
        "actual_boss_act1_win_rate": 0.75, "actual_boss_act2_win_rate": 0.25, "actual_boss_act3_win_rate": 0,
        "boss_act1_win_rate": 0.25, "boss_act2_win_rate": 0.5, "boss_act3_win_rate": 0.8,
        "act1_monster": 0.8, "act2_monster": 0.6, "act3_monster": 0.4,
        "act1_elite": 0.25, "act2_elite": 0.5, "act3_elite": 0.75,
        "deaths_monster": 4, "deaths_elite": 2, "deaths_boss": 1,
        "actions_card_reward": 7, "actions_shop": 5, "actions_event": 3, "actions_rest_site": 0,
        "actions_map": 6, "actions_rewards": 4,
        "loss_v_macro": 0.6, "entropy_macro": 0.4, "ev_macro": -0.15, "run_return": -2.2, "hp_delta": -7.5,
        "grad_norm": 3.25, "grad_clip": 0.125, "lr_now": 0.0003, "muon_lr": 0.02, "epochs": 2, "stale_frac": 0.25,
    }.items():
        train_points = data["chart_series"]["train"][key]
        summary_key = f"train_{key}" if key in ("floor_p90", "stuck") else key
        assert train_points[0][:3] == pytest.approx([100, expected, 1])
        assert overview[summary_key] == pytest.approx(train_points[-1][1])
        if key not in ("floor_p90", "stuck"):
            assert data["series"][key][0] == pytest.approx([100, expected])
    for key, eval_value in (("floor_p90", 99), ("stuck", 9)):
        assert overview[key] == eval_value
        assert data["chart_series"]["eval"][key] == [[100, eval_value, 1, None]]
        assert data["series"][key] == [[100, eval_value]]
    for key, value in (("grad_norm", 4), ("grad_clip", 0), ("stale_frac", 0.1)):
        assert data["series"][key][-1] == [200, value]
    for key in ("act3_monster", "actual_boss_act1_win_rate", "boss_act1_win_rate"):
        assert len(data["series"][key]) == 1


def test_curriculum_metrics_from_pairs_scalars_and_sparse_records(tmp_path):
    jsonl(tmp_path / "metrics.jsonl", {
        "step": 100, "version": 1, "curriculum": {"progress": 0, "mix_monster": [2, 8], "mix_elite": 0.25},
        "fh_loss": 0.125, "macro_frac": 0,
    }, {
        "step": 200, "version": 2, "progress": 0.8, "mix_monster": 0.75, "mix_elite": [3, 4],
        "fh_loss": 0, "macro_frac": 0.4,
    }, {"step": 300, "version": 3, "mix_monster": [0, 0], "mix_elite": [9, 2]})
    dashboard = server.Dashboard(tmp_path)
    data = get_json(dashboard, "/api/series")["arms"][0]
    overview = get_json(dashboard, "/api/overview")["arms"][0]
    for key, (first, last) in {
        "progress": (0, 0.8), "fh_loss": (0.125, 0), "macro_frac": (0, 0.4),
        "mix_monster": (0.25, 0.75), "mix_elite": (0.25, 0.75),
    }.items():
        assert data["series"][key] == [[100, first], [200, last]]
        assert data["chart_series"]["train"][key] == [[100, first, 1, None], [200, last, 2, None]]
        assert key not in data["chart_series"]["eval"]
        assert overview[key] == last


def test_insights_aggregate_eval_choices_encounters_deaths_and_deck(tmp_path):
    a, b = (tmp_path / name for name in ("arm_a", "arm_b"))
    a.mkdir()
    b.mkdir()
    jsonl(a / "eval.jsonl", {
        "version": 0,
        "cards": {"Sweep": [2, 3, 0, 1, 2, 0], "_SCREEN": [4, 5, 0, 1, 2, 0]},
        "relic": {"Compass": [1, 0, 1, 1, 0, 0], "_SCREEN": [2, 0, 2, 1, 0, 0]},
        "events": {"Gate:Enter": [3, 0, 0, 2, 0, 0]},
        "choices": {"REST_SITE:heal": 2, "REST_SITE:smith": 1, "SHOP:buy_card": 3, "SHOP:exit": 1},
        "encounters": {"act1:Monster:Scouts": [2, 3, -0.12], "act2:Elite:Guard": [0, 2, -0.2],
                       "act3:Boss:Sentinel": [1, 2, -0.12]},
        "bosses": {"2:Sentinel": [1, 2], "0:Warden": [0, 1]},
        "deaths": {"0:Monster:Scouts": 1, "1:Elite:Guard": 2, "0:Boss:Warden": 1},
        "deck_at": {"act1": {"count": 2, "avg_deck": 12, "avg_hp": 40, "avg_gold": 20},
                    "act3": {"count": 1, "avg_deck": 22}},
    }, {
        "eval": {
            "policy_version": 4,
            "cards": {"Sweep": {"acts_offered": [1, 0, 4], "acts_picked": [0, 0, 3]},
                      "_SCREEN": [3, 0, 5, 2, 0, 1]},
            "relics": {"Compass": [0, 2, 0, 0, 1, 0]},
            "events": {"Gate:Enter": [1, 2, 0, 0, 1, 0], "Gate:Leave": [1, 0, 0, 1, 0, 0]},
            "rest": {"heal": {"count": 2, "acts": [0, 2, 0]}, "upgrade": 3},
            "shop": {"relic": 1, "potion": 2, "purge": 2, "leave": 1},
            "encounters": {"0:Monster:Scouts": {"wins": 5, "total": 7, "avg_hp_delta": -0.06, "hp_count": 5}},
            "bosses": {"0:Warden": {"wins": 2, "attempts": 3}},
            "deaths": {"0:Monster:Scouts": 2, "2:Boss:Sentinel": 1},
            "deck_at": {"act1": [3, 15, 30, 160/3], "act2": [1, 18, 33, 50], "act3": [0, 0, 0, 0]},
        },
    })
    jsonl(b / "eval.jsonl", {"version": 7, "cards": {"Sweep": [4, 0, 0, 0, 0, 0]}})
    jsonl(b / "metrics.jsonl", {"version": 999, "step": 999, "cards": {"Sweep": [9, 0, 0, 9, 0, 0]}})
    dashboard = server.Dashboard(tmp_path)
    result = get_json(dashboard, "/api/insights")
    assert result["window"] == 5
    a_data, b_data = result["arms"]
    assert (a_data["name"], a_data["eval_count"], a_data["latest_eval_version"]) == ("arm_a", 2, 4)
    assert (b_data["name"], b_data["eval_count"], b_data["latest_eval_version"]) == ("arm_b", 1, 7)
    assert a_data["cards"] == {
        "items": [{"name": "Sweep", "offered": 10, "picked": 6, "rate": 0.6,
                   "acts_offered": [3, 3, 4], "acts_picked": [1, 2, 3]}],
        "screen_offered": 17, "screen_skipped": 6,
        "acts_screen_offered": [7, 5, 5], "acts_screen_skipped": [3, 2, 1],
    }
    assert b_data["cards"]["items"][0]["rate"] == 0
    assert a_data["relics"]["items"] == [{"name": "Compass", "offered": 4, "picked": 2, "rate": 0.5,
                                         "acts_offered": [1, 2, 1], "acts_picked": [1, 1, 0]}]
    assert (a_data["relics"]["screen_offered"], a_data["relics"]["screen_skipped"]) == (4, 1)
    assert a_data["events"] == [
        {"name": "Gate:Enter", "offered": 6, "picked": 3, "rate": 0.5,
         "acts_offered": [4, 2, 0], "acts_picked": [2, 1, 0]},
        {"name": "Gate:Leave", "offered": 1, "picked": 1, "rate": 1,
         "acts_offered": [1, 0, 0], "acts_picked": [1, 0, 0]},
    ]
    assert a_data["rest"] == {"heal": {"count": 4, "fraction": 0.5, "acts": [0, 2, 0]},
                              "upgrade": {"count": 4, "fraction": 0.5, "acts": [0, 0, 0]}}
    assert {name: (item["count"], item["fraction"]) for name, item in a_data["shop"].items()} == {
        "card": (3, 3/10), "relic": (1, 1/10), "potion": (2, 2/10), "purge": (2, 2/10), "leave": (2, 2/10),
    }
    encounters = {item["key"]: item for item in a_data["encounters"]}
    assert encounters == {
        "act1:Monster:Scouts": {"key": "act1:Monster:Scouts", "name": "Scouts", "act": 1, "room": "monster", "wins": 7,
                                "total": 10, "win_rate": 0.7, "avg_hp_delta": pytest.approx(-0.42/8)},
        "act2:Elite:Guard": {"key": "act2:Elite:Guard", "name": "Guard", "act": 2, "room": "elite", "wins": 0,
                             "total": 2, "win_rate": 0, "avg_hp_delta": -0.1},
        "act1:Boss:Warden": {"key": "act1:Boss:Warden", "name": "Warden", "act": 1, "room": "boss", "wins": 2,
                             "total": 4, "win_rate": 0.5, "avg_hp_delta": None},
        "act3:Boss:Sentinel": {"key": "act3:Boss:Sentinel", "name": "Sentinel", "act": 3, "room": "boss", "wins": 1,
                               "total": 2, "win_rate": 0.5, "avg_hp_delta": -0.06},
    }
    assert [(item["name"], item["count"], item["share"]) for item in a_data["deaths"]] == [
        ("Scouts", 3, 3/7), ("Guard", 2, 2/7), ("Warden", 1, 1/7), ("Sentinel", 1, 1/7),
    ]
    assert a_data["deck_at"] == {
        "act1": {"count": 5, "avg_deck": 13.8, "avg_hp": 34, "avg_gold": 40},
        "act2": {"count": 1, "avg_deck": 18, "avg_hp": 33, "avg_gold": 50},
        "act3": {"count": 1, "avg_deck": 22, "avg_hp": None, "avg_gold": None},
    }
    assert b_data["relics"]["items"] == b_data["events"] == b_data["encounters"] == b_data["deaths"] == []
    assert b_data["rest"] == b_data["shop"] == b_data["deck_at"] == {}


def test_insights_window_is_per_arm_in_log_order_and_reads_new_records(tmp_path):
    a, b = (tmp_path / name for name in ("arm_a", "arm_b"))
    a.mkdir()
    b.mkdir()
    path = a / "eval.jsonl"
    row = {"cards": {"Sweep": [1, 0, 0, 1, 0, 0]}}
    jsonl(path, *(row | {"version": i} for i in range(25)), row | {"version": 0})
    with path.open("a") as output:
        output.write('\nnot json\n{"version":')
    dashboard = server.Dashboard(tmp_path)
    for query, window, expected in (("", 5, 5), ("?window=20", 20, 20), ("?window=0", 0, 26), ("?window=1", 1, 1)):
        result = get_json(dashboard, f"/api/insights{query}")
        assert result["window"] == window
        first, empty = result["arms"]
        assert first["eval_count"] == first["cards"]["items"][0]["picked"] == expected
        assert first["latest_eval_version"] == 0
        assert empty["name"] == "arm_b"
        assert empty["eval_count"] == 0 and empty["latest_eval_version"] is None
        assert empty["cards"]["items"] == [] and empty["cards"]["screen_offered"] == 0
    for value in ("-1", "junk", "5.5", ""):
        status, _, body = request(dashboard, f"/api/insights?window={value}")
        assert status == 400
        assert json.loads(body) == {"error": "window must be a non-negative integer"}
    with path.open("a") as output:
        output.write('30}\n')
    updated = get_json(dashboard, "/api/insights?window=1")["arms"][0]
    assert updated["eval_count"] == 1 and updated["latest_eval_version"] == 30
    assert updated["cards"]["items"] == []


@pytest.fixture
def insights_from_cli(monkeypatch, tmp_path):
    """Run the CLI startup path and exercise the dashboard passed to its listener."""
    result = []

    class Listener:
        server_port = 8765

        def __init__(self, dashboard, host, port):
            self.dashboard = dashboard

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def serve_forever(self):
            result.append(get_json(self.dashboard, "/api/insights?window=1"))

    monkeypatch.setattr(server, "make_server", Listener)

    def run(*args):
        server.main(["--experiment-dir", str(tmp_path), *args])
        return result.pop()

    return run


def test_insights_catalog_media_is_filtered_resolved_and_sanitized(tmp_path, insights_from_cli):
    a, b = (tmp_path / name for name in ("arm_a", "arm_b"))
    a.mkdir()
    b.mkdir()
    offer = [1, 0, 0, 1, 0, 0]
    east = "Crossing.pages.INITIAL.options.EAST"
    west = "CROSSING.pages.SECOND.options.WEST"
    other = "CROSSING.pages.INITIAL.options.OTHER"
    jsonl(a / "eval.jsonl", {"cards": {"Outdated": offer}}, {
        "cards": {"SampleCard": offer, "Uncatalogued": offer, "_SCREEN": offer},
        "relics": {"SampleRelic": offer},
        "encounters": {"act1:Monster:ENCOUNTER.SampleGroup": [1, 2], "act1:Monster:SampleGroup": [1, 1]},
        "events": {east: offer, west: offer, other: offer, "Crossing": offer},
    })
    jsonl(b / "eval.jsonl", {
        "cards": {"SecondCard": offer},
        "deaths": {"act2:Elite:SampleGuard": 1},
        "events": {"FALLBACK.pages.INITIAL.options.OPT": offer},
    })
    path = tmp_path / "media.json"
    card = {"name": "示例卡牌", "image": "https://example.test/card.png", "preview": "/preview.png",
            "meta": "2 · 防御", "desc": "第一行\n第二行"}
    group = {"name": "示例队伍", "image": "/group.png",
             "images": ["/group-one.png", "http://example.test/group-two.png"]}
    path.write_text(json.dumps({
        "cards": {"samplecard": card | {"extra": "/omit.png"},
                  "secondcard": {"name": "另一张卡牌", "image": " https://[invalid", "preview": "JavaScript:bad()"},
                  "_SCREEN": {"name": "汇总"}, "outdated": {"name": "窗口外"}, "unused": {"name": "未引用"}},
        "relics": {"SAMPLERELIC": {"name": "示例遗物", "image": "data:image/png;base64,AAAA"}},
        "encounters": {"ACT1:MONSTER:samplegroup": group | {
            "images": ["javascript:bad()", group["images"][0], "data:image/png,invalid", "//example.test/image.png",
                       "/\\example.test/image.png", "/\texample.test/image.png", group["images"][1], 42],
        }, "ENCOUNTER.SAMPLEGUARD": {"name": "示例守卫", "image": " ftp://example.test/guard.png "}},
        "events": {
            "crossing": {"name": "路口", "image": " /crossing.png ", "meta": "选择路线", "desc": "路口说明", "options": {
                "east": {"name": "向东", "desc": "向东说明"},
                west.lower(): {"name": "向西"},
                "unused": {"name": "未引用选项"},
            }},
            "fallback.pages.initial.options.opt": {"name": "另一个事件", "image": "javascript:bad()"},
            "unused": {"name": "未引用事件"},
        },
        "other": {"SampleCard": {"name": "无关分类"}},
    }), encoding="utf-8")
    result = insights_from_cli("--catalog-media", str(path))
    assert result["window"] == 1
    assert [arm["name"] for arm in result["arms"]] == ["arm_a", "arm_b"]
    event = {"event_name": "路口", "image": "/crossing.png", "meta": "选择路线", "desc": "路口说明"}
    assert result["media"] == {
        "cards": {"SampleCard": card, "SecondCard": {"name": "另一张卡牌"}},
        "relics": {"SampleRelic": {"name": "示例遗物"}},
        "encounters": {"ENCOUNTER.SampleGroup": group, "SampleGroup": group,
                       "SampleGuard": {"name": "示例守卫"}},
        "events": {east: event | {"option_name": "向东", "desc": "向东说明"},
                   west: event | {"option_name": "向西"}, other: event, "Crossing": event,
                   "FALLBACK.pages.INITIAL.options.OPT": {"event_name": "另一个事件"}},
    }
    dashboard = server.DashboardState(tmp_path, catalog_media=path)
    assert get_json(dashboard, "/api/insights?window=0")["media"]["cards"]["Outdated"] == {"name": "窗口外"}
    status, headers, _ = request(dashboard, "/")
    assert status == 200
    assert "img-src 'self' https: http:" in headers["Content-Security-Policy"]


@pytest.mark.parametrize("catalog", [None, "missing", "invalid", "directory"])
def test_insights_catalog_media_is_optional(tmp_path, insights_from_cli, catalog):
    jsonl(tmp_path / "eval.jsonl", {"cards": {"SampleCard": [1, 0, 0, 1, 0, 0]}})
    path = tmp_path / "media.json"
    if catalog == "invalid":
        path.write_text("{", encoding="utf-8")
    if catalog == "directory":
        path.mkdir()
    result = insights_from_cli(*(["--catalog-media", str(path)] if catalog else []))
    assert result["arms"][0]["cards"]["items"][0]["name"] == "SampleCard"
    assert result["media"] == {}


def test_raw_detail_and_historical_paired_comparisons(tmp_path):
    a, b, c = (tmp_path / name for name in ("baseline", "candidate", "reference"))
    for arm in (a, b, c):
        arm.mkdir()
    train = {"kind": "train", "data": {"step": 4, "version": 1, "sps": 10}, "raw_values": {"x": [1, "two"]}}
    jsonl(a / "events.jsonl", train, {"kind": "decision", "step": 5, "version": 7})
    first = {"step": 4, "version": 1, "weights": "ema", "seed_results": [
        {"seed": "one", "win": False, "floor": 1, "act": 1}, {"seed": "two", "win": True, "floor": 3},
    ]}
    second = {"step": 4, "version": 2, "weights": "ema", "seed_results": [
        {"seed": "one", "win": True, "floor": 5}, {"seed": "two", "win": True, "floor": 4},
    ]}
    jsonl(a / "eval.jsonl", first, second, dict(second, version=3, weights="raw"))
    jsonl(b / "eval.jsonl", dict(second, step=8))
    jsonl(c / "eval.jsonl", dict(first, step=20))
    dashboard = server.Dashboard(tmp_path, [(path.name, path) for path in (a, b, c)])
    assert len(get_json(dashboard, "/api/overview")["arms"]) == 3
    assert get_json(dashboard, "/api/detail?arm=0&stream=metrics&version=1") == train
    assert get_json(dashboard, "/api/detail?arm=0&stream=eval&version=1") == first
    assert get_json(dashboard, "/api/detail?arm=0&stream=eval&version=2&step=4") == second
    assert request(dashboard, "/api/detail?arm=0&stream=eval&version=2&step=8")[0] == 404
    assert request(dashboard, "/api/detail?arm=0&stream=metrics&version=7")[0] == 404
    assert request(dashboard, "/api/detail?arm=3&stream=eval&version=1")[0] == 404
    for query in ("arm=0&stream=hardware&version=1", "arm=-1&stream=eval&version=1", "arm=0&stream=eval&version=bad",
                  "arm=0&stream=eval"):
        assert request(dashboard, f"/api/detail?{query}")[0] == 400
    chart = get_json(dashboard, "/api/series")["arms"][0]["chart_series"]
    assert [point[2] for point in chart["eval"]["win_rate"]] == [1, 2, 3]
    assert [point[2] for point in chart["eval_ema"]["win_rate"]] == [1, 2]
    for right in (0, 1):
        pair = get_json(dashboard, f"/api/paired?arm_a=0&version_a=1&arm_b={right}&version_b=2")["comparison"]
        assert [pair[key] for key in ("matched_seeds", "b_only", "win_rate_diff", "floor_mean_diff", "mcnemar_p_value")] == [
            2, 1, 0.5, 2.5, 1,
        ]
    assert get_json(dashboard, "/api/paired?arm_a=0&version_a=3&arm_b=1") == {"comparison": None}


def test_dedicated_logs_axes_metrics_and_version_zero(experiment):
    a, b = (experiment / name for name in ("arm_a_baseline", "arm_b_inc1"))
    now = int(time())
    metrics = {
        "total_steps": 100, "version": 4, "time": now - 200, "sps": 42,
        "win_rate": 0.99, "remote_used": 6, "admitted": 10, "ev_combat": 0.6, "ev_macro": -0.1,
        "loss_v_macro": 0.3, "entropy_macro": 1.1, "hp_delta": -10, "boss_win_rate": 0.35,
        "run_win_rate": 0.1, "run_floor_mean": 11, "run_reach_act2": 0.7, "run_reach_act3": 0.3,
        "run_return": -1, "act1_elite": [4, 5], "act2_elite": [2, 4], "act3_elite": [0, 1],
    }
    jsonl(a / "metrics.jsonl", metrics)
    jsonl(a / "eval.jsonl", {
        "total_steps": None, "version": 0, "time": now - 300,
        "seed_results": [{"seed": "EVAL001", "win": False, "floor": 5},
                         {"seed": "EVAL000", "win": True, "floor": 20}],
        "bosses": {"0:alpha": [1, 2], "0:beta": [2, 2], "1:gamma": [0, 1]},
    })
    jsonl(b / "eval.jsonl", {
        "total_steps": 130_000_000, "version": 5, "timestamp": now - 50,
        "seed_results": [{"seed": "EVAL001", "win": True, "floor": 20},
                         {"seed": "EVAL000", "win": False, "floor": 6}],
    })
    jsonl(a / "hardware.jsonl", {"time": now - 100, "gpus": [
        {"index": 2, "utilization.gpu": 72, "memory.used": 800, "memory.total": 24000,
         "power.draw": 212, "temperature.gpu": 71},
        {"index": "3", "power_w": 200, "temp_c": 77},
    ]})
    dashboard = server.Dashboard(experiment)
    result = get_json(dashboard, "/api/overview")
    arm = result["arms"][0]
    assert [arm[key] for key in ("version", "time", "eval_step", "eval_version", "floor_max")] == [4, now - 200, 0, 0, 20]
    assert [arm[key] for key in ("act1_boss_win_rate", "act2_boss_win_rate", "win_rate")] == [0.75, 0, 0.5]
    assert arm["bosses"]["0:alpha"] == {"wins": 1, "attempts": 2, "win_rate": 0.5}
    assert [arm[key] for key in ("local_steps", "act1_elite", "act2_elite", "act3_elite")] == [4, 0.8, 0.5, 0]
    assert arm["hardware"]["gpus"][1]["index"] == 3
    assert [arm[key] for key in ("power_w", "temp_c")] == [412, 77]
    comparison = result["comparison"]
    assert comparison["eval_step_a"] == 0
    assert comparison["per_seed_comparison"] == [
        {"seed": "EVAL000", "a_win": True, "a_floor": 20, "b_win": False, "b_floor": 6,
         "delta_floor": -14, "outcome": "a_only"},
        {"seed": "EVAL001", "a_win": False, "a_floor": 5, "b_win": True, "b_floor": 20,
         "delta_floor": 15, "outcome": "b_only"},
    ]
    result = get_json(dashboard, "/api/series")
    assert result["chart_point_fields"] == ["step", "value", "version", "elapsed_hours"]
    arm_series = result["arms"][0]
    series, chart = arm_series["series"], arm_series["chart_series"]
    for key in ("remote_used", "ev_combat", "ev_macro", "loss_v_macro", "entropy_macro", "hp_delta",
                "boss_win_rate", "run_win_rate", "run_floor_mean", "run_reach_act2", "run_reach_act3", "run_return"):
        assert arm[key] == metrics[key]
        assert series[key] == [[100, metrics[key]]]
    assert series["version"] == [[0, 0], [100, 4]]
    assert series["time"] == [[0, now - 300], [100, now - 200]]
    assert chart["train"]["win_rate"] == [[100, 0.99, 4, 100 / 3600]]
    assert chart["eval"]["win_rate"] == [[0, 0.5, 0, 0]]
    assert chart["hardware"]["power_w"] == [[None, 412, None, 200 / 3600]]
    assert chart["hardware"]["temp_c"] == [[None, 77, None, 200 / 3600]]


def test_run_config_checkpoint_inventory_and_raw_exports(experiment):
    a, b = (experiment / name for name in ("arm_a_baseline", "arm_b_inc1"))
    config = dict(batch_steps=800, minibatch=200, grad_accum=4, epochs=3,
                  optimizer="muon", lr=0.0003, muon_lr=0.02, ema_decay=0.99)
    (a / "config.json").write_text(json.dumps({"trainer": config, "restart": False}))
    (b / "config.json").write_text(json.dumps({"trainer": config, "restart": True}))
    checkpoint = a / "checkpoints" / "step-100000000"
    (checkpoint / "weights.pt").write_bytes(b"weights")
    (checkpoint / "optimizer.pt").write_bytes(b"optimizer")
    (checkpoint / "linked.pt").symlink_to("weights.pt")
    dashboard = server.Dashboard(experiment)
    response = get_json(dashboard, "/api/runs")
    first, second = response["arms"]
    assert first["config"] == {"trainer": config, "restart": False}
    assert second["config_source"] == "config.json"
    assert response["config_diff"][0] == {
        "key": "restart", "a": False, "b": True, "a_present": True, "b_present": True, "equal": False,
    }
    assert [r["key"] for r in response["batch_parity"]] == list(server.BATCH_FIELDS)
    assert all(r["equal"] for r in response["batch_parity"])
    assert first["checkpoint_count"] == 2 and second["checkpoint_count"] == 1
    assert first["checkpoints"][0] == {
        "path": "checkpoints/step-100000000", "kind": "directory", "size_bytes": 16,
        "files": [{"path": "optimizer.pt", "size_bytes": 9}, {"path": "weights.pt", "size_bytes": 7}],
    }
    assert first["raw_files"]["metrics.jsonl"] == (a / "metrics.jsonl").stat().st_size
    for stream in ("metrics", "eval", "hardware"):
        status, headers, body = request(dashboard, f"/api/export?arm=0&stream={stream}")
        assert status == 200
        assert headers.get_content_type() == "application/x-ndjson"
        assert headers["Content-Disposition"] == f'attachment; filename="{stream}.jsonl"'
        assert headers["Cache-Control"] == "no-store"
        assert body == (a / f"{stream}.jsonl").read_bytes()
    native_lines = (b / "telemetry.jsonl").read_bytes().splitlines(keepends=True)
    assert request(dashboard, "/api/export?arm=arm_b_inc1&stream=eval")[2] == native_lines[2]
    assert request(dashboard, "/api/export?arm=1&stream=metrics")[2] == b"".join(native_lines[:2])
    assert request(dashboard, "/api/export?arm=../&stream=eval")[0] == 404
    assert request(dashboard, "/api/export?arm=0&stream=../config.json")[0] == 400
    assert request(dashboard, "/api/export?arm=0")[0] == 400
