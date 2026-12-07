// Run: start the API on :8765, then  node --experimental-strip-types --no-warnings checks/gate_values.ts
// Drift gate page: recomputes, from results/pipeline/<dataset>_full_s<seed>.csv (smoke files excluded),
// every per-experience number the page shows (means over seeds with ddof = 1 std, decision / rollback /
// ADWIN counts, totals) and compares them with /api/pipeline/<dataset>. Datasets without full results
// must return status "pending".
import { readdirSync, readFileSync } from "node:fs";

const DIR = "../../results/pipeline";
let ok = 0, bad = 0;
const eq = (w: string, a: unknown, b: unknown) => {
  const sa = JSON.stringify(a), sb = JSON.stringify(b);
  if (sa === sb) ok++; else { bad++; console.log("MISMATCH", w, sa, "vs", sb); }
};
const close = (w: string, a: number | null, b: number | null) => {
  if (a === null || b === null) return eq(w, a, b);
  if (Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b))) ok++; else { bad++; console.log("MISMATCH", w, a, "vs", b); }
};
const numOrNull = (s: string | undefined) => (s === undefined || s === "" || Number.isNaN(Number(s)) ? null : Number(s));
const ms = (xs: (number | null)[]) => {
  const v = xs.filter((x): x is number => x !== null);
  if (!v.length) return { mean: null, std: null, n: 0 };
  const m = v.reduce((a, b) => a + b, 0) / v.length;
  return { mean: m, std: v.length > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1)) : 0, n: v.length };
};
const csvRows = (path: string) => {
  const [head, ...lines] = readFileSync(path, "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return lines.map((l) => Object.fromEntries(l.split(",").map((v, i) => [cols[i], v])));
};

for (const ds of ["philadelphia", "chicago", "elliptic"]) {
  const api = await (await fetch(`http://127.0.0.1:8765/api/pipeline/${ds}`)).json();
  const files = readdirSync(DIR).filter((f) => new RegExp(`^${ds}_full_s\\d+\\.csv$`).test(f)).sort();
  if (!files.length) { eq(`${ds} pending without files`, api.status, "pending"); continue; }
  const rows = files.flatMap((f) => csvRows(`${DIR}/${f}`));
  eq(`${ds} sources`, api.sources, files.map((f) => `results/pipeline/${f}`));
  eq(`${ds} seeds`, api.seeds, [...new Set(rows.map((r) => Number(r.seed)))].sort((a, b) => a - b));
  const exps = [...new Set(rows.map((r) => Number(r.experience)))].sort((a, b) => a - b);
  eq(`${ds} experiences`, api.experiences.length, exps.length);
  exps.forEach((e, i) => {
    const rs = rows.filter((r) => Number(r.experience) === e), x = api.experiences[i];
    eq(`${ds} E${e} label`, x.experience, `E${e}`);
    for (const [k, col] of [["breadth", "gate_breadth"], ["p_value", "gate_p_value"], ["canary_recall", "canary_recall"],
      ["auprc", "auprc"], ["recall_at_1pct", "recall_at_1pct"], ["excluded", "gate_n_excluded"],
      ["excluded_injected", "gate_n_excluded_injected"], ["false_alerts", "n_false_alerts"], ["n", "n"]] as const) {
      const want = ms(rs.map((r) => numOrNull(r[col])));
      close(`${ds} E${e} ${k} mean`, x[k].mean, want.mean);
      close(`${ds} E${e} ${k} std`, x[k].std, want.std);
    }
    const counts: Record<string, number> = {};
    for (const d of ["first", "stable", "regime_change", "anomaly"]) {
      const c = rs.filter((r) => r.gate_decision === d).length;
      if (c) counts[d] = c;
    }
    eq(`${ds} E${e} decisions`, x.decisions, counts);
    eq(`${ds} E${e} rollbacks`, x.rollbacks, rs.filter((r) => r.canary_decision === "rolled_back").length);
    eq(`${ds} E${e} adwin cuts`, x.adwin_cuts, rs.filter((r) => r.gate_adwin_cut === "True").length);
  });
  eq(`${ds} totals`, api.totals, {
    experiences_gated: rows.filter((r) => r.gate_decision === "regime_change" || r.gate_decision === "anomaly").length,
    rows: rows.length,
    rollbacks: rows.filter((r) => r.canary_decision === "rolled_back").length,
    excluded: rows.reduce((a, r) => a + (numOrNull(r.gate_n_excluded) ?? 0), 0),
    excluded_injected: rows.reduce((a, r) => a + (numOrNull(r.gate_n_excluded_injected) ?? 0), 0),
  });
}
console.log(`${ok} checks passed, ${bad} mismatches`);
process.exit(bad ? 1 : 0);
