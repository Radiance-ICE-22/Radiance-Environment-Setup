// Fly to (Phase 6 end to end): an instruction in words → semantic goal → course → SV-Net student → flights,
// through figs/fly_to.py. The "Fly to" document is the form with every run; each run is its own document.
import { useEffect, useState } from "react";
import { active, ApiError, cohortVideoUrl, FLY_STAGES, FlyParse, FlyStage, flyApi, FlyToRun, FlyToStatus } from "../api";
import { Select, usePoll, useShowJob } from "../components";
import { Problem, ToProblems, ToProperties } from "../shell/core";
import { useAppData } from "../shell/data";
import { Icon } from "../shell/icons";
import { Pill, Prop, PropSection, StepStrip, Tile } from "../shell/Panes";

const STAGE_HELP: Record<FlyStage, string> = {
  parse: "rule-based: split at “then”, commas and “and <verb>” into goals in the order spoken, drop the command words and keep each object phrase; “stop at …” / “… and wait” stops there, “come back” returns to the start",
  query: "the default semantic query on the CPU (CLIP pyramid lift + OWLv2 and VLM goal check, and the colour if the phrase names one); a rejected goal ends the run",
  course: "capture start → each goal's approach point in order (fly past, or at rest for the pause) → the start again or the last goal; a single-goal course ends with a 2 s hover at the goal; up to three via points per hop, planned so that the path flown keeps 0.30 m from the scenery where it can",
  train: "svnet_pipeline.py: Maverick_cn on data_beta_wide, 100 commNet epochs, expert Viper_fixed (GPU, ~2–3.5 h, 10–40 GB)",
  eval: "svnet_eval.py: 43 flights (clean; nominal, challenged, extreme on seeds 0 and 1)",
};
const STATE: Record<string, [string, string]> = {
  running: ["running", "running"], done: ["succeeded", "done"], stopped: ["queued", "stopped"], failed: ["failed", "failed"],
  not_found: ["warning", "not in the scene"], blocked: ["warning", "no clear route"],
};
const fmt = (v?: number[] | null) => (v ? `(${v.map((x) => x.toFixed(2)).join(", ")})` : "—");
const viaText = (v: number[][]) => (v.length ? `via ${v.map(fmt).join(", ")}` : "straight");
const plan = (gs: { phrase: string; stop: boolean }[], ret: boolean) =>
  gs.map((g, i) => `${i + 1}. ${g.phrase}${g.stop ? " (stop)" : ""}`).join(" → ") + (ret ? " → start" : "");

function useSubmitFly() {
  const show = useShowJob();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const submit = async (r: FlyToRun) => {
    setBusy(true); setErr(null);
    try { const out = await flyApi.submit(r); show(out.id); return out; }
    catch (e) { setErr(e instanceof ApiError ? e.message : String(e)); return null; } finally { setBusy(false); }
  };
  return { busy, err, submit };
}

function StatePill({ r }: { r: FlyToStatus }) {
  const [s, label] = STATE[r.state ?? ""] ?? ["queued", r.state ?? "—"];
  return <Pill s={s} label={`${r.stage ?? "?"}: ${label}`} />;
}

function score(r: FlyToStatus) {
  const s = r.scores?.Maverick_cn;
  return s ? `${s.ok}/${s.n}${s.ok_own != null ? ` · ${s.ok_own}/${s.n}` : ""}` : "—";
}

export default function FlyToPage({ name }: { name?: string }) {
  return name ? <RunPage name={name} /> : <NewRun />;
}

// ── the form and every run ────────────────────────────────────────────────────
function NewRun() {
  const d = useAppData();
  const runs = usePoll(() => flyApi.runs(), 5000);
  const loadable = d.scenes.filter((s) => s.loadable).map((s) => s.scene);
  const [text, setText] = useState("");
  const [scene, setScene] = useState<string | undefined>(undefined);
  const [start, setStart] = useState<"auto" | "capture" | "far">("auto");
  const [parsed, setParsed] = useState<FlyParse | null>(null);
  const [ret, setRet] = useState(false);                       // --return (the words can also ask for it)
  const [stops, setStops] = useState<boolean[] | null>(null);  // per-goal override of the words
  const [pause, setPause] = useState(1);
  const { busy, err, submit } = useSubmitFly();
  const sc = scene ?? (loadable.includes("backroom") ? "backroom" : loadable[0]);

  useEffect(() => {
    if (!text.trim()) { setParsed(null); return; }
    const t = setTimeout(() => { flyApi.parse(text, ret).then((p) => { setParsed(p); setStops(null); }).catch(() => setParsed(null)); }, 250);
    return () => clearTimeout(t);
  }, [text, ret]);
  const goals = (parsed?.goals ?? []).map((g, i) => ({ ...g, stop: stops?.[i] ?? g.stop }));
  const multi = goals.length > 1 || !!parsed?.return;

  const existing = (runs.data ?? []).find((r) => r.name === parsed?.name);
  const ready = !!parsed?.phrase && !parsed.problem && !!sc;
  const go = async (stop?: FlyStage) => {
    const stopArg = stops ? (goals.some((g) => g.stop) ? goals.flatMap((g, i) => (g.stop ? [String(i + 1)] : [])).join(",") : "none") : undefined;
    const out = await submit({ instruction: text.trim(), scene: sc!, start, ...(stop ? { stop_after: stop } : {}),
      ...(multi ? { pause, ...(stopArg ? { stop: stopArg } : {}) } : {}), ...(ret ? { return_to_start: true } : {}) });
    if (out) setTimeout(() => (location.hash = `#/flyto/${out.name}`), 300);
  };
  const probs: Problem[] = [
    ...(text.trim() && parsed && !parsed.phrase ? [{ severity: "error" as const, where: "instruction", message: "No object left after dropping the command words: say what to fly to." }] : []),
    ...(text.trim() && parsed?.problem ? [{ severity: "error" as const, where: "instruction", message: `Cannot fly this as worded: ${parsed.problem}.` }] : []),
    ...(existing ? [{ severity: "info" as const, where: "run", message: `${existing.name} exists (${existing.stage}: ${existing.state}); queuing again continues it.` }] : []),
    ...(d.machine?.disk ? [{ severity: "info" as const, where: "disk", message: `Training needs 10–40 GB; ${d.machine.disk.free_gb} GB free.` }] : []),
  ];

  return (
    <>
      <div className="tiles cols-2">
        <Tile title="Fly to" icon="semantic" meta="instruction → goal → course → student → flights">
          <div className="fields">
            <label className="f">Instruction
              <input value={text} placeholder="fly to the red tool chest" maxLength={200} onChange={(e) => setText(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter" && ready && !busy) go("course"); }} />
              <span className={`hint ${text.trim() && parsed && (!parsed.phrase || parsed.problem) ? "bad" : ""}`}>
                {!text.trim() ? "say what to fly to; several goals: “fly past the X, stop at the Y, then the Z and come back”" : !parsed ? "…" : !parsed.phrase ? "no object found" : parsed.problem ? <>cannot fly this as worded: {parsed.problem}</>
                  : multi ? <><b>{plan(goals, parsed.return)}</b> · run <span className="mono">{parsed.name}</span></>
                  : <>object <b>“{parsed.phrase}”</b> · run <span className="mono">{parsed.name}</span></>}
              </span></label>
            <Select label="Scene (one trained model)" value={sc} options={loadable} allowDefault={false} onChange={(v) => setScene(v)} />
            <Select label="Course start" value={start} options={["auto", "capture", "far"] as const} allowDefault={false}
              onChange={(v) => setStart((v ?? "auto") as "auto" | "capture" | "far")}
              hint="auto: the capture start, or the farthest capture position if the goal is under 2 m from it" />
          </div>
          {multi && <table className="small" style={{ marginTop: 6 }}>
            <thead><tr><th>#</th><th>goal</th><th>at the goal</th></tr></thead>
            <tbody>{goals.map((g, i) => (
              <tr key={i}><td className="mono">{i + 1}</td><td><b>{g.phrase}</b></td>
                <td><select value={g.stop ? "stop" : "pass"} onChange={(e) => setStops(goals.map((x, j) => (j === i ? e.target.value === "stop" : x.stop)))}>
                  <option value="pass">fly past (approach distance)</option><option value="stop">stop there</option></select></td></tr>))}
              {parsed?.return && <tr><td className="mono">{goals.length + 1}</td><td><b>back to the start</b></td><td className="muted">at rest</td></tr>}
            </tbody></table>}
          <div className="row" style={{ marginTop: 6, gap: 14 }}>
            <label className="check small"><input type="checkbox" checked={ret || !!parsed?.return} disabled={!!parsed?.return && !ret}
              onChange={(e) => setRet(e.target.checked)} />Return to the start at the end{parsed?.return && !ret ? " (the instruction says so)" : ""}</label>
            {multi && <label className="check small">Pause at a stop
              <input type="number" min={0} max={10} step={0.5} value={pause} style={{ width: 60 }}
                onChange={(e) => setPause(Math.min(10, Math.max(0, Number(e.target.value) || 0)))} /> s</label>}
          </div>
          {err && <p className="err">{err}</p>}
          <div className="row" style={{ marginTop: 8 }}>
            <button disabled={busy || !ready} onClick={() => go("course")}>Find the goal and course (CPU, ~1 min)</button>
            <button className="primary" disabled={busy || !ready} onClick={() => go()}>Train and fly (GPU, ~3–4 h)</button>
          </div>
          <p className="muted small" style={{ marginTop: 6 }}>Each object phrase goes to the default semantic query; if the goal check rejects one the run stops
            there. Otherwise a course is written from the course start through each goal's approach point (1 m from the object, or up to 2.5 m where the drone's level camera would miss it) in the
            order spoken, a student (Maverick_cn) is trained on it, and it flies the 43 evaluation flights. Each run is a queued job;
            re-queuing an instruction continues its run.</p>
        </Tile>
        <Tile title="How it works" icon="steps">
          <StepStrip steps={FLY_STAGES.map((s) => ({ name: s, tip: STAGE_HELP[s] }))} />
          <ul className="small" style={{ marginTop: 8 }}>
            {FLY_STAGES.map((s) => <li key={s}><b>{s}</b>: {STAGE_HELP[s]}</li>)}
          </ul>
        </Tile>
      </div>

      <Tile title="Runs" icon="route" meta=".fly_to/<run>/status.json · click to open" className="flush">
        <table>
          <thead><tr><th>run</th><th>instruction</th><th>object</th><th>stage</th><th>goal check</th><th>course</th><th title="student flights that pass on the course's schedule · on the flight's own clock">schedule · own clock</th><th title="student flights that touch the scenery">touch</th><th>updated</th></tr></thead>
          <tbody>
            {(runs.data ?? []).map((r) => (
              <tr key={r.name} className="click" onClick={() => (location.hash = `#/flyto/${r.name}`)}>
                <td><b>{r.name}</b></td><td>{r.instruction ?? "—"}</td><td>{r.phrase ?? "—"}</td><td><StatePill r={r} /></td>
                <td className="mono">{r.goals && r.goals.length > 1 ? r.goals.map((g) => g.goal?.accept_score ?? "—").join(" · ") : r.goal?.accept_score ?? "—"}{(r.accepted === false || r.goals?.some((g) => g.accepted === false)) && <span className="bad"> rejected</span>}</td>
                <td className="mono">{r.course_summary ? `${r.course_summary.length_m} m · ${r.course_summary.duration_s} s` : "—"}</td>
                <td className="mono">{score(r)}</td><td className={r.scores?.Maverick_cn?.touch ? "mono bad" : "mono"}>{r.scores?.Maverick_cn?.touch ?? "—"}</td><td className="muted small">{r.updated?.replace("T", " ") ?? "—"}</td>
              </tr>))}
            {runs.data && runs.data.length === 0 && <tr><td colSpan={9} className="muted">None yet.</td></tr>}
          </tbody>
        </table>
      </Tile>
      <ToProperties>
        <div className="props-title"><Icon name="semantic" size={16} />Fly to</div>
        <PropSection title="Request">
          <Prop k="Instruction">{text || "—"}</Prop><Prop k={multi ? "Goals" : "Object"}>{multi ? plan(goals, !!parsed?.return) : parsed?.phrase || "—"}</Prop>
          <Prop k="Run" mono>{parsed?.name ?? "—"}</Prop><Prop k="Scene">{sc ?? "—"}</Prop><Prop k="Start">{start}</Prop>
        </PropSection>
        <PropSection title="Recipe">
          <Prop k="Student">Maverick_cn</Prop><Prop k="Expert">Viper_fixed</Prop><Prop k="Data">data_beta_wide</Prop>
          <Prop k="commNet">100 epochs</Prop><Prop k="Evaluation">43 flights</Prop>
        </PropSection>
      </ToProperties>
      <ToProblems items={probs} />
    </>
  );
}

// ── one run ─────────────────────────────────────────────────────────────────
function RunPage({ name }: { name: string }) {
  const d = useAppData();
  const run = usePoll(() => flyApi.run(name), 5000, [name]);
  const { busy, err, submit } = useSubmitFly();
  const r = run.data;
  const job = d.jobs.find((j) => j.kind === "flyto" && j.params?.name === name && active(j.status));
  if (run.err) return <p className="err pad">{run.err}</p>;
  if (!r) return <p className="muted pad">Loading…</p>;

  const cur = FLY_STAGES.indexOf(r.stage ?? "parse");
  const bad = r.state === "failed" || r.state === "not_found" || r.state === "blocked";
  const wrongColour = (r.multi ? r.goals ?? [] : [{ phrase: r.phrase, goal: r.goal }])
    .filter((g) => g.goal?.colour && g.goal.colour.share < g.goal.colour.min).map((g) => ({ query: g.phrase, colour: g.goal!.colour }))[0];
  const steps = FLY_STAGES.map((s, i) => ({
    name: s, tip: STAGE_HELP[s],
    state: (i < cur || (i === cur && (r.state === "done" || r.state === "stopped")) ? "done"
      : i === cur && bad ? "bad" : i === cur && job ? "run" : "") as "done" | "bad" | "run" | "",
    sub: s === "train" && r.train_steps ? `${r.train_steps.length}/${7 * (r.legs?.length || 1)} steps` : s === "eval" && r.scores?.Maverick_cn ? `${r.scores.Maverick_cn.n}/43` : undefined,
  }));
  // several goals: re-send the plan as it was run (stops, pause, return), so continuing never rebuilds the course
  const keep: Partial<FlyToRun> = r.multi && r.goals ? {
    stop: r.goals.some((g) => g.stop) ? r.goals.flatMap((g, i) => (g.stop ? [String(i + 1)] : [])).join(",") : "none",
    ...(r.pause_s != null ? { pause: r.pause_s } : {}), ...(r.return_to_start ? { return_to_start: true } : {}),
  } : {};
  const again = (extra: Partial<FlyToRun> = {}) =>
    submit({ instruction: r.instruction!, scene: r.scene!, name: r.name, ...keep, ...extra });
  const videos = r.videos ?? [];
  const vid = (pilot: string) => videos.find((v) => v.endsWith(`_${pilot}_rgb.mp4`));

  return (
    <>
      <Tile title={<>“{r.instruction}”</>} icon="semantic" meta={<>{r.scene} · <span className="mono">{r.name}</span>{job && <> · <Pill s="running" label={`#${job.id}`} /></>}</>}>
        <StepStrip steps={steps} />
        {r.error && <p className="err" style={{ marginTop: 6 }}>{r.error}</p>}
        {r.state === "not_found" && <p className="muted" style={{ marginTop: 6 }}>{wrongColour
          ? <>The best match for “{wrongColour.query}” in {r.scene} does not look {wrongColour.colour!.word}, so there is nothing to fly to. If it is the right object, leave the colour out.</>
          : <>“{r.phrase}” is not in {r.scene}: the goal check rejected every candidate, so there is nothing to fly to.</>}</p>}
        {err && <p className="err">{err}</p>}
        {!job && r.state === "running" && <p className="muted small" style={{ marginTop: 6 }}>Running outside Galley's queue
          (fly_to.py from a terminal): the actions come back when it ends. If it was killed, run it again from the terminal.</p>}
        <div className="row" style={{ marginTop: 8 }}>
          {!job && r.state !== "running" && r.state !== "done" && r.state !== "not_found" && <button className="primary" disabled={busy} onClick={() => again()}>Continue (train and fly)</button>}
          {!job && r.state !== "running" && r.state === "blocked" && <button disabled={busy} onClick={() => again({ force: true })}>Fly anyway</button>}
          {!job && r.state !== "running" && <button disabled={busy} onClick={() => again({ redo: "course", stop_after: "course" })}>Redo the course</button>}
          {!job && r.state !== "running" && <button disabled={busy} onClick={() => again({ redo: "query", stop_after: "course" })}>Ask again</button>}
          {r.course && r.course_summary && <a className="push" href={`#/course/${r.scene}/${r.course}`}>Open the course</a>}
          {r.phrase && !r.multi && <a className="push" href={`#/splat/${r.scene}/${encodeURIComponent(r.phrase)}`}>Show the goal in the splat</a>}
          {r.train_steps && r.train_steps.length > 0 && (r.legs?.length
            ? r.legs.map((g, i) => <a key={g.name} className="push" href={`#/svnet/${g.name}`}>Leg {i + 1} cohort</a>)
            : <a className="push" href={`#/svnet/${r.cohort}`}>Open the cohort</a>)}
        </div>
      </Tile>

      <div className="tiles cols-2">
        <Tile title={r.multi ? "Goals" : "Goal"} icon="goal" className={r.multi ? "flush" : undefined}>
          {r.multi && r.goals ? <table>
            <thead><tr><th>#</th><th>object</th><th>at the goal</th><th>goal check</th><th>approach</th></tr></thead>
            <tbody>{r.goals.map((g, i) => (
              <tr key={i}><td className="mono">{i + 1}</td><td><b>{g.phrase}</b></td><td>{g.stop ? `stop ${r.pause_s ?? 1} s` : "fly past"}</td>
                <td className="mono">{g.goal_checked === undefined && !g.goal ? "—" : g.accepted ? <Pill s="succeeded" label={String(g.goal?.accept_score)} /> : <Pill s="failed" label="rejected" />}</td>
                <td className="mono">{fmt(g.goal?.approach)}</td></tr>))}
              {r.return_to_start && <tr><td className="mono">{r.goals.length + 1}</td><td><b>back to the start</b></td><td>at rest</td><td>—</td><td>—</td></tr>}
            </tbody></table>
          : r.goal ? <table><tbody>
            <tr><td>Object</td><td><b>{r.phrase}</b> {r.accepted ? <Pill s="succeeded" label="accepted" /> : <Pill s="failed" label="rejected" />}</td></tr>
            <tr><td>Position</td><td className="mono">{fmt(r.goal.position)}</td></tr>
            <tr><td>Approach</td><td className="mono">{fmt(r.goal.approach)} · gap {r.goal.gap ?? "—"} m{r.goal.view != null ? ` · ${Math.round(100 * r.goal.view)} % of it in the drone's image` : ""}</td></tr>
            <tr><td>Goal check</td><td className="mono">{r.goal.accept_score ?? "—"} (accept ≥ {r.goal.accept_threshold ?? 0.072}) · OWLv2 {r.goal.owl ?? "—"}</td></tr>
            {r.goal.colour && <tr><td>Colour check</td><td className="mono">{r.goal.colour.word} {r.goal.colour.share.toFixed(2)} (accept ≥ {r.goal.colour.min})</td></tr>}
            <tr><td>Candidates</td><td>{r.goal.n_candidates}{r.goal.ambiguous ? " · ambiguous" : ""} · query {r.query_s ?? "—"} s</td></tr>
          </tbody></table> : <p className="muted">{r.stage === "parse" ? "Not queried yet." : "No candidate."}</p>}
        </Tile>
        <Tile title="Course" icon="route">
          {r.course_summary ? <table><tbody>
            <tr><td>Name</td><td className="mono">{r.course}</td></tr>
            <tr><td>Length · duration</td><td className="mono">{r.course_summary.length_m} m · {r.course_summary.duration_s} s (top speed {r.course_summary.v_max} m/s)</td></tr>
            <tr><td>Closest pass</td><td className="mono">{r.course_summary.min_gap_m ?? "—"} m from the scenery (drone sphere 0.19 m)</td></tr>
            {r.course_summary.vias && <tr><td>Route</td><td>{viaText(r.course_summary.vias)}</td></tr>}
            {r.course_summary.hops?.map((h, i) => <tr key={`h${i}`}><td>Hop {i + 1}</td><td>to <b>{h.to}</b>: {viaText(h.vias ?? (h.via ? [h.via] : []))} · gap {h.min_gap_m ?? "—"} m</td></tr>)}
            {r.legs?.map((g, i) => <tr key={g.name}><td>Leg {i + 1}</td><td><span className="mono">{g.name}</span> · {g.duration_s} s with the hold · own student · gap {g.min_gap_m ?? "—"} m</td></tr>)}
            {r.course_summary.problems.map((p) => <tr key={p}><td className="bad">Problem</td><td>{p}</td></tr>)}
          </tbody></table> : <p className="muted">No course yet.</p>}
        </Tile>
      </div>

      {r.scores && Object.keys(r.scores).length > 0 && (
        <Tile title="Evaluation flights" icon="chart" meta={r.legs?.length ? "success: every leg within 1 m of its own schedule, every stop held, ends within 0.5 m of the goal" : "success: within 1 m of the expert's schedule, stops within 0.5 m of the goal"} className="flush">
          <table>
            <thead><tr><th>pilot</th><th>median end</th><th>pass</th><th>all</th>{Object.keys(Object.values(r.scores)[0].by_eval).map((k) => <th key={k} title={k}>{k.replace(/^eval_/, "")}</th>)}</tr></thead>
            <tbody>
              {Object.entries(r.scores).flatMap(([p, s]) => [
                <tr key={p}><td><b>{p}</b>{p.startsWith("Viper") && <span className="muted small"> (expert)</span>}</td>
                  <td className="mono">{s.median_end_m ?? "—"} m</td><td style={{ whiteSpace: "nowrap" }}>on schedule</td><td className="mono"><b>{s.ok}/{s.n}</b></td>
                  {Object.values(s.by_eval).map((v, i) => <td key={i} className="mono">{v}</td>)}</tr>,
                ...(s.ok_own != null && s.by_eval_own ? [
                  <tr key={`${p}-own`}><td /><td /><td style={{ whiteSpace: "nowrap" }}>own clock</td><td className="mono"><b>{s.ok_own}/{s.n}</b></td>
                    {Object.values(s.by_eval_own).map((v, i) => <td key={i} className="mono">{v}</td>)}</tr>] : []),
                ...(s.touch != null && s.by_eval_touch ? [
                  <tr key={`${p}-touch`}><td /><td /><td style={{ whiteSpace: "nowrap" }}>touch scenery</td>
                    <td className={s.touch ? "mono bad" : "mono"}><b>{s.touch}/{s.n}</b></td>
                    {Object.values(s.by_eval_touch).map((v, i) => <td key={i} className={v.startsWith("0/") ? "mono" : "mono bad"}>{v}</td>)}</tr>] : []),
              ])}
            </tbody>
          </table>
          {Object.values(r.scores).some((s) => s.ok_own != null) && <p className="muted small" style={{ padding: "4px 8px 0" }}>
            Own clock: the same pass after the one time shift (up to 3 s) that suits {r.legs?.length ? "each leg" : "the flight"} best. It forgives an early or late flight, not a wrong path, a wrong end or a stop cut short.</p>}
          {(() => { const s = r.scores.Maverick_cn; return s?.touch != null && <p className="muted small" style={{ padding: "4px 8px 0" }}>
            Touch scenery: flights whose 0.19 m drone sphere meets the scanned points. The simulator has no collisions, so they can still pass: <b>{s.ok_clear}/{s.n}</b> student
            flights pass on schedule without contact; smallest gap {s.gap_min_m} m. An estimate: plain walls and floors have few points.</p>; })()}
          {!r.legs?.length && <p className="muted small" style={{ padding: "4px 8px" }}>The expert steers by position, so it fails every flight with 3 m position noise (challenged, extreme) by design.</p>}
        </Tile>)}

      {r.goal_passes && r.goal_passes.length > 0 && (
        <Tile title="Goals visited" icon="goal" meta="student flights that came within 0.5 m of each goal's approach point" className="flush">
          <table>
            <thead><tr><th>#</th><th>object</th><th>at the goal</th><th>within {r.goal_passes[0].near_m} m</th><th>median closest</th></tr></thead>
            <tbody>{r.goal_passes.map((g, i) => (
              <tr key={i}><td className="mono">{i + 1}</td><td><b>{g.phrase}</b></td><td>{g.stop ? "stop" : "fly past"}</td>
                <td className="mono">{g.within}/{g.n}</td><td className="mono">{g.median_m ?? "—"} m</td></tr>))}</tbody>
          </table>
        </Tile>)}

      {videos.length > 0 && (
        <Tile title="Clean flight" icon="video" meta="onboard camera, FiGS">
          <div className="tiles cols-2">
            {["Maverick_cn", "expert"].map((p) => vid(p) && (
              <figure key={p}><video controls src={cohortVideoUrl(r.cohort!, vid(p)!)} /><figcaption>{p === "expert" ? "Expert (MPC)" : `Student ${p}`}</figcaption></figure>))}
          </div>
        </Tile>)}

      <ToProperties>
        <div className="props-title"><Icon name="semantic" size={16} />{r.name}</div>
        <PropSection title="Run">
          <Prop k="Instruction">{r.instruction}</Prop><Prop k={r.multi ? "Goals" : "Object"}>{r.phrase}</Prop><Prop k="Scene">{r.scene}</Prop>
          <Prop k="Stage">{r.stage}</Prop><Prop k="State" tone={bad ? "bad" : r.state === "done" ? "ok" : undefined}>{r.state}</Prop>
          <Prop k="Started">{r.started?.replace("T", " ")}</Prop><Prop k="Updated">{r.updated?.replace("T", " ")}</Prop>
        </PropSection>
        <PropSection title="Training">
          <Prop k="Cohort" mono>{r.cohort}</Prop><Prop k="Steps done">{r.train_steps?.join(", ") || "—"}</Prop>
        </PropSection>
      </ToProperties>
    </>
  );
}
