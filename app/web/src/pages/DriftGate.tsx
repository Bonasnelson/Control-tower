import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { MeanStd, PipelineExperience, PipelineResp } from "../api";
import { useApi } from "../api";
import { ChartPanel, DataTable, Figure, Loader, PageHeader, Panel, Segmented, Source, axisProps, tooltipProps } from "../components/ui";
import { CHART, EMPHASIS } from "../palette";

type Dataset = "philadelphia" | "chicago" | "elliptic";
const DATASETS: { value: Dataset; label: string }[] = [
  { value: "philadelphia", label: "Philadelphia" },
  { value: "chicago", label: "Chicago" },
  { value: "elliptic", label: "Elliptic" },
];
const DECISION_LABEL: Record<string, string> = {
  first: "first", stable: "stable", regime_change: "regime change", anomaly: "anomaly (narrow)",
};

const f2 = (m: MeanStd) => (m.mean == null ? "–" : m.mean.toFixed(2));
const fms = (m: MeanStd, d = 2) => (m.mean == null ? "–" : `${m.mean.toFixed(d)} ± ${(m.std ?? 0).toFixed(d)}`);
const fint = (m: MeanStd) => (m.mean == null ? "–" : Math.round(m.mean).toLocaleString("en-US"));
const decisions = (e: PipelineExperience) =>
  Object.entries(e.decisions).map(([d, n]) => `${DECISION_LABEL[d] ?? d} ×${n}`).join(", ") || "–";

function GateView({ d }: { d: PipelineResp }) {
  const beta = d.gate.beta ?? undefined;
  const t = d.totals;
  const nSeeds = d.seeds.length;
  const chart = d.experiences.map((e) => ({
    name: e.experience, breadth: e.breadth.mean, canary: e.canary_recall.mean,
    decisions: decisions(e), rollbacks: e.rollbacks,
  }));
  const tip = (label: string, unit: string) => ({
    ...tooltipProps,
    formatter: (v: unknown): [string, string] =>
      [typeof v === "number" ? v.toFixed(3) : "–", `${label} (mean of ${nSeeds} seeds)${unit}`],
    labelFormatter: (name: string): string => {
      const row = chart.find((r) => r.name === name);
      return row ? `${name} · gate: ${row.decisions} · rollbacks: ${row.rollbacks}/${nSeeds}` : String(name);
    },
  });
  return (
    <div className="space-y-8">
      <div className="grid gap-6 sm:grid-cols-3">
        <Figure label="Experiences held back by the gate" value={`${t.experiences_gated} of ${t.rows}`}
          note={`regime change or anomaly, over ${nSeeds} seed${nSeeds > 1 ? "s" : ""} × experiences`} />
        <Figure label="Records kept out of training" value={t.excluded.toLocaleString("en-US")}
          note={`${t.excluded_injected.toLocaleString("en-US")} of them known fraud (evaluation labels)`} />
        <Figure label="Updates rolled back by the canary" value={`${t.rollbacks} of ${t.rows}`}
          note="weights restored to the last accepted version" />
      </div>

      <ChartPanel title="Breadth of the shift per experience"
        lead={<>Share of the new experience above τ, the 99th percentile of the reference surprisal. A shift
          at or above β{beta != null ? ` = ${beta}` : ""} counts as broad (candidate regime change); below it, as narrow.
          E1 has no reference.</>}
        source={d.sources.join(", ")}>
        <ChartPanel.Chart summary={`Bar chart of the mean breadth per experience for ${d.dataset}, with the β threshold line.`}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chart} margin={{ top: 16, right: 16, left: 0, bottom: 0 }} accessibilityLayer>
              <CartesianGrid vertical={false} stroke={CHART.grid} />
              <XAxis dataKey="name" {...axisProps} />
              <YAxis {...axisProps} width={44} tickFormatter={(v: number) => v.toFixed(2)} />
              <Tooltip {...tip("breadth", "")} />
              {beta != null && (
                <ReferenceLine y={beta} stroke={CHART.ink3} strokeDasharray="4 4"
                  label={{ value: `β = ${beta}`, position: "insideTopRight", fill: CHART.ink2, fontSize: CHART.fontSize }} />
              )}
              <Bar dataKey="breadth" fill={EMPHASIS} radius={[4, 4, 0, 0]} maxBarSize={40} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
        </ChartPanel.Chart>
        <ChartPanel.Table>
          <DataTable caption="Breadth per experience" minWidth={0}
            columns={[{ key: "e", label: "Experience" }, { key: "b", label: "Breadth (mean ± std)", align: "right" },
              { key: "d", label: "Gate decisions over seeds" }]}
            rows={d.experiences.map((e) => ({ e: e.experience, b: fms(e.breadth, 3), d: decisions(e) }))} />
        </ChartPanel.Table>
      </ChartPanel>

      <ChartPanel title="Canary recall after each update"
        lead="Share of the frozen known-fraud canary records above a threshold set at a 1% false-positive rate on the known-good canary records. An update whose recall drops more than 0.05 below the last accepted version is rolled back."
        source={d.sources.join(", ")}>
        <ChartPanel.Chart summary={`Bar chart of the mean canary recall per experience for ${d.dataset}.`}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chart} margin={{ top: 16, right: 16, left: 0, bottom: 0 }} accessibilityLayer>
              <CartesianGrid vertical={false} stroke={CHART.grid} />
              <XAxis dataKey="name" {...axisProps} />
              <YAxis {...axisProps} width={44} domain={[0, 1]} tickFormatter={(v: number) => v.toFixed(1)} />
              <Tooltip {...tip("canary recall", "")} />
              <Bar dataKey="canary" fill={EMPHASIS} radius={[4, 4, 0, 0]} maxBarSize={40} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
        </ChartPanel.Chart>
        <ChartPanel.Table>
          <DataTable caption="Canary recall per experience" minWidth={0}
            columns={[{ key: "e", label: "Experience" }, { key: "r", label: "Canary recall (mean ± std)", align: "right" },
              { key: "b", label: "Rollbacks", align: "right" }]}
            rows={d.experiences.map((e) => ({ e: e.experience, r: fms(e.canary_recall), b: `${e.rollbacks} of ${e.seeds}` }))} />
        </ChartPanel.Table>
      </ChartPanel>

      <Panel title="Every experience" lead={`Scored before the model learns from it (predict-then-learn). Means over seeds ${d.seeds.join(", ")}; counts are over seeds.`}>
        <DataTable caption="Pipeline results per experience" minWidth={980}
          columns={[
            { key: "e", label: "Exp." }, { key: "n", label: "Records", align: "right" }, { key: "fr", label: "Known fraud", align: "right" },
            { key: "au", label: "AUPRC", align: "right" }, { key: "rc", label: "Recall@1%", align: "right" },
            { key: "fa", label: "False alerts", align: "right" }, { key: "d", label: "Gate" },
            { key: "p", label: "MMD p", align: "right" }, { key: "cut", label: "ADWIN cuts", align: "right" },
            { key: "x", label: "Kept out (fraud)", align: "right" }, { key: "c", label: "Canary recall", align: "right" },
            { key: "rb", label: "Rollbacks", align: "right" },
          ]}
          rows={d.experiences.map((e) => ({
            e: e.steps ? `${e.experience} (steps ${e.steps})` : e.experience,
            n: fint(e.n), fr: fint(e.n_fraud), au: f2(e.auprc), rc: f2(e.recall_at_1pct), fa: fint(e.false_alerts),
            d: decisions(e), p: e.p_value.mean == null ? "–" : e.p_value.mean.toFixed(3), cut: `${e.adwin_cuts}/${e.seeds}`,
            x: `${fint(e.excluded)} (${fint(e.excluded_injected)})`, c: f2(e.canary_recall), rb: `${e.rollbacks}/${e.seeds}`,
          }))} />
        <p className="mt-4 text-xs text-ink-3">
          AUPRC and recall use the evaluation labels only (injected anomalies for the cities, illicit transactions for Elliptic);
          “–” means the experience has no known fraud. Files: {d.sources.map((s) => <Source key={s} path={s} />)}
        </p>
      </Panel>
    </div>
  );
}

export default function DriftGate() {
  const [ds, setDs] = useState<Dataset>("philadelphia");
  const st = useApi<PipelineResp>(`/api/pipeline/${ds}`);
  return (
    <div>
      <PageHeader title="Drift gate, feedback and canary"
        lead="The full pipeline (M1–M5) per experience: what the drift gate decided before each update, how many records it kept out of training, and whether the canary test accepted or rolled back the update.">
        <Segmented label="Dataset" value={ds} onChange={setDs} options={DATASETS} />
      </PageHeader>
      <Loader state={st} pendingTitle="No full pipeline run yet">{(d) => <GateView d={d} />}</Loader>
    </div>
  );
}
