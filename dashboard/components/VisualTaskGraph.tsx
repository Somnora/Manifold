"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { ShowOlder } from "@/components/ShowOlder";
import { isActiveJob, type Task } from "@/lib/api";
import { formatDate } from "@/lib/format";
import { useGpuWords } from "@/lib/gpuWords";
import { jobTitle } from "@/lib/jobGoals";
import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  Controls,
  MiniMap,
  Handle,
  Position,
  MarkerType,
  useNodesState,
  useEdgesState,
  useReactFlow,
  type Node,
  type Edge,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";

const NODE_W = 220;
const NODE_H = 120; // with a title of two lines; only layout math uses it
const COL_STRIDE = NODE_W + 60;
const ROW_STRIDE = NODE_H + 24;
const FEW = 12; // jobs drawn first: more of them are too small to read
const MORE = 24;
// Around the graph. On the left there is room for the zoom buttons, which
// otherwise lie on the first job of the lowest row.
const PADDING = { x: 0.12, y: 0.12, left: "56px" } as const;

function itsMachine(task: Task, gpu: (type: string) => string): string {
  if (task.instance_id) return task.machine ? `on ${gpu(task.machine)}` : "";
  return task.status === "queued" ? "no machine yet" : "no machine";
}

function TaskNode({ data }: { data: { task: Task; before: boolean; after: boolean } }) {
  const { task } = data;
  const gpu = useGpuWords();
  const isRunning = task.status === "running";
  const isFailed = task.status === "failed";
  const isSuccess = task.status === "succeeded";
  const isSkipped = task.status === "skipped";

  return (
    <div
      className={`rounded-lg border p-3.5 w-[220px] transition-all shadow-sm ${
        isRunning
          ? "border-amber-200 bg-amber-50"
          : isSuccess
          ? "border-emerald-200 bg-emerald-50"
          : isFailed
          ? "border-red-200 bg-red-50"
          : isSkipped
          ? "border-zinc-200 bg-zinc-100 opacity-70"
          : "border-zinc-200 bg-white"
      }`}
    >
      {/* A dot only where an arrow ends. */}
      {data.after && (
        <Handle
          type="target"
          position={Position.Left}
          className="w-2 h-2 !bg-zinc-400 !border-0"
        />
      )}
      <div className="flex items-start justify-between gap-2 mb-1.5">
        <span className="line-clamp-2 text-xs font-medium text-zinc-900" title={jobTitle(task.template)}>
          {jobTitle(task.template)}
        </span>
        <span
          className={`mt-1 h-2 w-2 shrink-0 rounded-full ${
            isRunning
              ? "bg-amber-400 animate-ping"
              : isSuccess
              ? "bg-emerald-400"
              : isFailed
              ? "bg-red-400"
              : "bg-zinc-400"
          }`}
        />
      </div>

      <div className="text-[11px] text-zinc-500 font-mono truncate">
        {task.id}
      </div>

      <div className="mt-2 flex items-center justify-between text-[10px] text-zinc-500 border-t border-zinc-200 pt-1.5">
        <span className="min-w-0 truncate">{itsMachine(task, gpu)}</span>
        <span className="uppercase font-semibold tracking-wider text-zinc-600">
          {task.status}
        </span>
      </div>
      {data.before && (
        <Handle
          type="source"
          position={Position.Right}
          className="w-2 h-2 !bg-zinc-400 !border-0"
        />
      )}
    </div>
  );
}

const nodeTypes = { taskNode: TaskNode };

// Layout and arrows both come from depends_on. (An earlier version drew an arrow
// from each job to the next one in the list, as if two unrelated jobs were a
// pipeline. What the queue does not know must not be on the screen.)

// The jobs that run after one another, one list for each group of them. Those
// with a job that is not done come first, then the newest.
export function chainsOf(tasks: Task[]): Task[][] {
  const byId = new Map(tasks.map((t) => [t.id, t]));
  const beside = new Map<string, string[]>(); // what runs right before or after it
  for (const task of tasks)
    for (const before of task.depends_on ?? [])
      if (byId.has(before)) {
        beside.set(task.id, [...(beside.get(task.id) ?? []), before]);
        beside.set(before, [...(beside.get(before) ?? []), task.id]);
      }
  const chains: Task[][] = [];
  const seen = new Set<string>();
  for (const { id } of tasks) {
    if (seen.has(id) || !beside.has(id)) continue;
    const chain = [id];
    seen.add(id);
    for (const one of chain) // it grows while we walk through it
      for (const other of beside.get(one) ?? [])
        if (!seen.has(other)) {
          seen.add(other);
          chain.push(other);
        }
    chains.push(chain.map((one) => byId.get(one)!));
  }
  const goesOn = (chain: Task[]) => chain.some(isActiveJob);
  return [...chains.filter(goesOn), ...chains.filter((chain) => !goesOn(chain))];
}

// Further right always means "runs later". Each chain has rows of its own, so
// that no arrow of one crosses another.
function layoutChains(chains: Task[][]): { nodes: Node[]; edges: Edge[]; rows: number } {
  const tasks = chains.flat();
  const byId = new Map(tasks.map((t) => [t.id, t]));
  const parentsOf = (t: Task) => (t.depends_on ?? []).filter((p) => byId.has(p));
  const isParent = new Set(tasks.flatMap(parentsOf));

  // The longest way from a job without a parent to this one.
  const depths = new Map<string, number>();
  const depth = (task: Task): number => {
    const known = depths.get(task.id);
    if (known !== undefined) return known;
    depths.set(task.id, 0); // a circle cannot be queued; if there is one, it ends here
    const d = Math.max(0, ...parentsOf(task).map((p) => 1 + depth(byId.get(p)!)));
    depths.set(task.id, d);
    return d;
  };

  let top = 0;
  const nodes: Node[] = [];
  for (const chain of chains) {
    const used = new Map<number, number>(); // column -> how many rows of it
    for (const task of chain) {
      const column = depth(task);
      const row = used.get(column) ?? 0;
      used.set(column, row + 1);
      nodes.push({
        id: task.id,
        position: { x: column * COL_STRIDE, y: (top + row) * ROW_STRIDE },
        data: { task, before: isParent.has(task.id), after: parentsOf(task).length > 0 },
        type: "taskNode",
      });
    }
    top += Math.max(...used.values());
  }

  const edges: Edge[] = tasks.flatMap((task) =>
    parentsOf(task).map((parentId) => {
      const isRunning = task.status === "running";
      const isSkipped = task.status === "skipped";
      const stroke = isRunning ? "#f59e0b" : isSkipped ? "#a1a1aa" : "#71717a";
      return {
        id: `e-${parentId}-${task.id}`,
        source: parentId,
        target: task.id,
        animated: isRunning,
        markerEnd: { type: MarkerType.ArrowClosed, color: stroke,
                     width: 18, height: 18 },
        style: {
          stroke,
          strokeWidth: 2,
          // A dead edge (the child was skipped) reads as severed.
          ...(isSkipped ? { strokeDasharray: "6 4" } : {}),
        },
      };
    }),
  );
  return { nodes, edges, rows: top };
}

function Canvas({
  computed,
  onSelect,
}: {
  computed: { nodes: Node[]; edges: Edge[] };
  onSelect: (t: Task) => void;
}) {
  const [nodes, setNodes, onNodesChange] = useNodesState(computed.nodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState(computed.edges);
  const { fitView } = useReactFlow();

  // Which jobs are on screen, not how often we polled: the list is rebuilt
  // every 4s with fresh object identities, and re-fitting on identity alone
  // would yank the viewport out from under anyone reading it. So would a job
  // that only changed its state.
  const signature = computed.nodes.map((n) => n.id).join(",");
  const states = computed.nodes
    .map((n) => n.data.task as Task)
    .map((t) => `${t.status} ${t.machine}`)
    .join(",");

  useEffect(() => {
    // Not at every poll: a node that is set again is hidden until it is measured.
    setNodes(computed.nodes);
    setEdges(computed.edges);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [signature, states]);

  useEffect(() => {
    // Re-fit AFTER React Flow has measured the new nodes. `fitView` as a
    // prop only fires once at mount, so a graph that grows by polling
    // silently drifts off screen - which is what left this panel showing a
    // clipped middle band of a much taller column.
    const frame = requestAnimationFrame(() =>
      fitView({ padding: PADDING, duration: 250 }),
    );
    return () => cancelAnimationFrame(frame);
  }, [signature, fitView]);

  const onNodeClick = useCallback(
    (_: React.MouseEvent, node: Node) => {
      const task = (node.data as { task?: Task })?.task;
      if (task) onSelect(task);
    },
    [onSelect],
  );

  return (
    <ReactFlow
      nodes={nodes}
      edges={edges}
      onNodesChange={onNodesChange}
      onEdgesChange={onEdgesChange}
      nodeTypes={nodeTypes}
      onNodeClick={onNodeClick}
      fitView
      fitViewOptions={{ padding: PADDING }}
      // The default floor is 0.5, which cannot fit a tall graph into a
      // short canvas - fitView silently gives up and the graph stays
      // clipped. 0.04 lets it zoom out to whatever the data needs.
      minZoom={0.04}
      maxZoom={1.5}
      proOptions={{ hideAttribution: true }}
      colorMode="dark"
    >
      <Background gap={16} />
      <Controls className="!bg-zinc-100 !border-zinc-200 !fill-zinc-500" />
      {/* Only once the graph is big enough to need one. At 200x150 on a
          400px canvas the minimap covered a quarter of the view, and its
          zinc-950 background on a zinc-950 canvas rendered as an opaque
          black slab sitting over the jobs. */}
      {nodes.length > 12 && (
        <MiniMap
          pannable
          zoomable
          // Literal hex, not a zinc class: the dark theme remaps the zinc
          // scale, so `bg-zinc-900` here rendered as a LIGHT panel against
          // the dark canvas - the same trap the template editor documents.
          style={{ width: 132, height: 92, backgroundColor: "#18181b",
                   border: "1px solid #3f3f46", borderRadius: 6 }}
          maskColor="rgba(9, 9, 11, 0.6)"
          nodeStrokeWidth={0}
          nodeColor={(n) => {
            const s = (n.data as { task?: Task })?.task?.status;
            return s === "succeeded"
              ? "#34d399"
              : s === "failed"
              ? "#f87171"
              : s === "running"
              ? "#fbbf24"
              : "#71717a";
          }}
        />
      )}
    </ReactFlow>
  );
}

export function VisualTaskGraph({ chains }: { chains: Task[][] }) {
  const gpu = useGpuWords();
  const [limit, setLimit] = useState(FEW);
  // The job as it is now, and not as it was when somebody clicked on it.
  const [selected, setSelected] = useState("");
  const { shown, computed } = useMemo(() => {
    const shown: Task[][] = [];
    for (const chain of chains) // never a part of one
      if (shown.flat().length < limit) shown.push(chain);
    return { shown: shown.flat(), computed: layoutChains(shown) };
  }, [chains, limit]);
  const selectedTask = shown.find((t) => t.id === selected);
  // As high as the jobs need to be read, within the window.
  const height = Math.min(620, Math.max(220, computed.rows * ROW_STRIDE * 0.9 + 50));

  return (
    <div className="flex flex-col rounded-lg border border-zinc-200 bg-white p-4">
      <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
        What runs after what
      </h2>
      <p className="mt-1 text-xs text-zinc-500">
        An arrow leads to the job that runs after. Jobs without one are only in
        the lists below.
      </p>

      <div
        className="relative mt-3 w-full shrink-0 overflow-hidden rounded-lg border border-zinc-200 bg-zinc-950"
        style={{ height }}
      >
        {/* Made anew when its height changes: the graph is fitted into what is there. */}
        <ReactFlowProvider key={height}>
          <Canvas computed={computed} onSelect={(t) => setSelected(t.id)} />
        </ReactFlowProvider>
      </div>
      <ShowOlder
        shown={shown.length}
        of={chains.flat().length}
        what="jobs that run after one another"
        onMore={() => setLimit((n) => n + MORE)}
      />

      {/* Task Output Drawer */}
      {selectedTask && (
        <div className="mt-4 rounded-lg border border-zinc-200 bg-zinc-50 p-4 shrink-0">
          <div className="flex items-center justify-between border-b border-zinc-200 pb-2 mb-3">
            <h3 className="text-xs font-semibold text-zinc-900">
              {jobTitle(selectedTask.template)}{" "}
              <span className="font-mono">({selectedTask.id})</span>
            </h3>
            <button
              onClick={() => setSelected("")}
              className="text-xs text-zinc-500 hover:text-zinc-900"
            >
              Close
            </button>
          </div>
          <div className="grid grid-cols-2 gap-4 text-xs">
            <div>
              <span className="text-zinc-500 block mb-1">Its settings</span>
              <pre className="rounded bg-zinc-950 p-2 text-zinc-600 font-mono text-[11px] overflow-x-auto max-h-32">
                {JSON.stringify(selectedTask.parameters, null, 2)}
              </pre>
            </div>
            <div>
              <span className="text-zinc-500 block mb-1">How it went</span>
              <div className="rounded bg-zinc-950 p-2 text-zinc-600 font-mono text-[11px] space-y-1">
                <div>
                  Status: <span className="text-emerald-700">{selectedTask.status}</span>
                </div>
                {selectedTask.exit_code !== null && (
                  <div>Exit code: {selectedTask.exit_code}</div>
                )}
                <div>
                  Started:{" "}
                  {selectedTask.started_at ? formatDate(selectedTask.started_at) : "not yet"}
                </div>
                {selectedTask.finished_at && (
                  <div>Ended: {formatDate(selectedTask.finished_at)}</div>
                )}
                {selectedTask.machine && <div>Machine: {gpu(selectedTask.machine)}</div>}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
