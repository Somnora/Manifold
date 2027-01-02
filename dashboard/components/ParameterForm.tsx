"use client";

import { useEffect, useState } from "react";
import { api, type Template, type TemplateParameter } from "@/lib/api";
import { BringAlong, MoreFiles } from "@/components/BringAlong";
import { isText, WRITTEN_BY_HAND } from "@/components/TextFile";
import { placed, type Along, type Picked } from "@/lib/jobFiles";
import { fieldTitle } from "@/lib/jobGoals";
import { modelName, nameFromLink } from "@/lib/modelName";

// What was typed, or the template's default.
function valueOf(p: TemplateParameter, values: Record<string, string>): string {
  if (p.name in values) return values[p.name];
  return p.default != null ? String(p.default) : "";
}

// "1 to 10", for the line above the field.
function rangeOf({ min, max }: TemplateParameter): string {
  if (min != null && max != null) return `, ${min} to ${max}`;
  if (min != null) return `, ${min} or more`;
  return max != null ? `, ${max} or less` : "";
}

// So many optional fields are shown without being asked for.
const FEW = 4;

// The whole point of this component: it renders ANY template's parameter
// schema. Adding a new template YAML requires zero frontend changes.
// The field with the model of a job that has one: llamacpp-serve calls it `model`.
export const modelField = (t: Template) =>
  t.parameters.find((p) => p.name === "model_id" || p.name === "model")?.name ?? "model_id";

export function ParameterForm({
  template,
  onSubmit,
  submitting,
  progress = "",
  onStop,
  initialValues,
  initialFiles,
  onModelChange,
  suggested,
  said,
  showsScript,
  onShowScript,
  onCopy,
  onRead,
  whenEmpty,
  decided,
  front,
  children,
}: {
  template: Template;
  // `along`: the files that come from this computer with the job.
  onSubmit: (values: Record<string, unknown>, along: Along[]) => void;
  submitting: boolean;
  // How far its files are, while they are sent, and what ends that.
  progress?: string;
  onStop?: () => void;
  // Seed field values (e.g. a model preset filling model_id). Remount the
  // form with a new `key` to re-seed; the user can still edit afterward.
  initialValues?: Record<string, string>;
  // What comes along from the start: the file of a field by the field's name,
  // and files that no field names.
  initialFiles?: { fields: Record<string, Picked>; more: Along[] };
  // Fires with the model in the form (typed, seeded, or default) so the page
  // can run the advisory model-vs-VRAM fit check. "" for a job without one.
  onModelChange?: (model: string) => void;
  // What the family of the chosen model needs in some fields. Only offered:
  // somebody's own version of a model can need something else.
  suggested?: Record<string, string>;
  // What became of the last click on the button, shown under it.
  said?: React.ReactNode;
  // Whether the config of the job is open below the form. Kept by the page: the
  // form is made anew with each model that is picked.
  showsScript: boolean;
  onShowScript: (show: boolean) => void;
  // Somebody wants a template of their own that begins with this one and these values.
  onCopy: (values: Record<string, unknown>) => void;
  // Opens a text file that a field names, where it is known on which filesystem it is.
  // `renamed` is for when it was saved under another name.
  onRead?: (path: string, renamed: (path: string) => void) => void;
  // By a field's name: what helps somebody who has nothing to put into it yet.
  // `fill` puts a value into this field, and others into those that nobody filled in.
  whenEmpty?: Record<
    string,
    (fill: (values: Record<string, string>) => void) => React.ReactNode
  >;
  // Fields that something else on the page answers: sent with these values, not shown.
  decided?: Record<string, string>;
  // Optional fields that stand outside the fold.
  front?: string[];
  // What else is asked before the button: where it runs, and what that costs.
  children?: React.ReactNode;
}) {
  const [values, setValues] = useState<Record<string, string>>(
    () => ({ ...initialValues }),
  );
  
  const [renderedYaml, setRenderedYaml] = useState("");
  const [renderError, setRenderError] = useState("");
  const [paramLineMapping, setParamLineMapping] = useState<Record<string, number[]>>({});
  const [more, setMore] = useState(false);
  const [focusedField, setFocusedField] = useState<string | null>(null);
  const [picked, setPicked] = useState<Record<string, Picked | undefined>>(
    () => ({ ...initialFiles?.fields }),
  );
  const [others, setOthers] = useState<Along[]>(() => initialFiles?.more ?? []);

  const currentValue = (p: TemplateParameter) => valueOf(p, { ...values, ...decided });
  const answers = JSON.stringify(decided ?? {});
  const modelParam = template.parameters.find((p) => p.name === modelField(template));

  // A preset's other values belong to its model, its parsers above all: with
  // those of another one a server can give empty answers. So the ones that
  // nobody changed go when another model is typed, and come back with it.
  function change(name: string, value: string) {
    setValues((v) => {
      const next = { ...v, [name]: value };
      if (name !== modelParam?.name || !initialValues?.[name]) return next;
      if (value === initialValues[name]) return { ...initialValues, ...next };
      for (const [key, seeded] of Object.entries(initialValues)) {
        if (key !== name && next[key] === seeded) delete next[key];
      }
      return next;
    });
  }

  // What buttons put into the form. Another button replaces that, but nothing typed.
  const [proposed, setProposed] = useState<Record<string, string>>(
    () => ({ ...initialValues }),
  );
  function fill(name: string, all: Record<string, string>) {
    change(name, all[name]);
    setValues((v) => {
      const next = { ...v, [name]: all[name] };
      for (const [key, value] of Object.entries(all))
        if (!next[key] || next[key] === proposed[key]) next[key] = value;
      return next;
    });
    setProposed((before) => ({ ...before, ...all }));
  }

  // A chosen file or folder fills in the field as well.
  function pick({ name, names_file }: TemplateParameter, chosen: Picked | undefined) {
    setPicked((all) => ({ ...all, [name]: chosen }));
    if (!chosen) return;
    if (!Array.isArray(chosen)) change(name, chosen.name);
    else if (!names_file?.folder)
      change(name, `${names_file?.below ? "" : "inbox/"}${chosen[0].name}`);
  }

  const modelValue = modelParam ? currentValue(modelParam) : "";
  useEffect(() => {
    onModelChange?.(modelValue);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelValue]);

  // There is no config without these, so none is asked for.
  const missing = template.parameters
    .filter((p) => p.required && currentValue(p) === "")
    .map((p) => fieldTitle(p.name))
    .join(", ");

  // Debounced live render
  useEffect(() => {
    if (missing) return;
    const payload: Record<string, unknown> = {};
    for (const p of template.parameters) {
      const raw = valueOf(p, { ...values, ...JSON.parse(answers) });
      if (raw === "") continue;
      payload[p.name] = raw;
    }

    let cancelled = false;
    const handler = setTimeout(() => {
      api.renderTemplate(template.name, payload).then(
        (res) => {
          if (cancelled) return;
          setRenderedYaml(res.rendered);
          setParamLineMapping(res.param_line_mapping || {});
          setRenderError("");
        },
        (err) => {
          // What is on screen is not the config of these values.
          if (!cancelled)
            setRenderError(err instanceof Error ? err.message : String(err));
        },
      );
    }, 300);

    return () => {
      cancelled = true;
      clearTimeout(handler);
    };
  }, [values, answers, template, missing]);

  function filledIn() {
    const payload: Record<string, unknown> = {};
    for (const p of template.parameters) {
      const raw = p.names_model ? modelName(currentValue(p)) : currentValue(p);
      if (raw === "") continue; // let backend apply defaults / flag missing
      payload[p.name] = raw;    // backend coerces types from the schema
    }
    return payload;
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const along = template.parameters.flatMap((p) => {
      const [chosen, value] = [picked[p.name], currentValue(p)];
      return p.names_file && chosen && value ? placed(p.names_file, value, chosen) : [];
    });
    onSubmit(filledIn(), [...along, ...others]);
  }

  const field =
    "w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm transition-colors focus:border-teal-500 focus:ring-1 focus:ring-teal-500";

  // What has to be filled in stands first, and so does what the chosen model
  // needs and does not have: a click on the shelf fills it in (Phase 595).
  // The rest is folded away when it is much: a model server has 20 of them.
  // A field moves up only out of a closed fold and then stays: moved while
  // somebody types in it, it loses what they type (Phase 566).
  const [inFront, setInFront] = useState<string[]>([]);
  const comesUp = template.parameters
    .filter((p) => suggested?.[p.name] && suggested[p.name] !== currentValue(p))
    .map((p) => p.name)
    .filter((name) => !inFront.includes(name));
  if (!more && comesUp.length > 0) setInFront([...inFront, ...comesUp]);
  const shown = template.parameters.filter((p) => !(p.name in (decided ?? {})));
  const optional = shown.filter(
    (p) => !p.required && !inFront.includes(p.name) && !front?.includes(p.name),
  );
  const folded = optional.length > FEW ? optional : [];
  const changed = folded.filter(
    (p) => values[p.name] && values[p.name] !== String(p.default ?? ""),
  ).length;

  const fieldFor = (p: TemplateParameter) => (
    <div key={p.name}>
      <label className="block text-xs font-medium text-zinc-600">
        <span className="flex items-baseline justify-between mb-1.5">
          <span>
            {fieldTitle(p.name)}
            {p.required && <span className="ml-1 text-red-500">*</span>}
          </span>
          <span className="font-normal text-zinc-400">
            <span className="font-mono">{p.name}</span>
            {rangeOf(p)}
          </span>
        </span>
        {p.type === "boolean" ? (
          <select
            name={p.name}
            className={field}
            value={currentValue(p) || "false"}
            onFocus={() => setFocusedField(p.name)}
            onBlur={() => setFocusedField(null)}
            onChange={(e) => change(p.name, e.target.value)}
          >
            <option value="true">true</option>
            <option value="false">false</option>
          </select>
        ) : p.choices && !p.or_repo ? (
          <select
            name={p.name}
            className={field}
            value={currentValue(p)}
            required={p.required}
            onFocus={() => setFocusedField(p.name)}
            onBlur={() => setFocusedField(null)}
            onChange={(e) => change(p.name, e.target.value)}
          >
            {/* What is chosen is shown even when it is none of them. */}
            {[...new Set([currentValue(p), ...p.choices.map(String)])].map((c) => (
              <option key={c} value={c}>
                {c || (p.choices?.includes("") ? "(empty)" : "Choose one")}
              </option>
            ))}
          </select>
        ) : (
          <>
          <input
            name={p.name}
            className={field}
            // A value it cannot take is no help in a closed fold.
            onInvalid={() => setMore(true)}
            list={p.choices ? `${p.name}-choices` : undefined}
            type={p.type === "string" ? "text" : "number"}
            step={p.type === "number" ? "any" : undefined}
            min={p.min}
            max={p.max}
            value={currentValue(p)}
            placeholder={p.default != null ? String(p.default) : ""}
            required={p.required}
            onFocus={() => setFocusedField(p.name)}
            onBlur={() => setFocusedField(null)}
            onChange={(e) =>
              change(p.name, p.names_model ? nameFromLink(e.target.value) : e.target.value)}
          />
          {p.choices && (
            <datalist id={`${p.name}-choices`}>
              {p.choices.map((c) => <option key={c} value={c} />)}
            </datalist>
          )}
          </>
        )}
        <span className="mt-1 block font-normal text-zinc-400">
          {p.description}
        </span>
        {suggested?.[p.name] && suggested[p.name] !== currentValue(p) && (
          <button
            type="button"
            onClick={() => change(p.name, suggested[p.name])}
            className="mt-1 rounded border border-amber-200 bg-amber-50 px-2 py-0.5 font-normal text-amber-800 hover:bg-amber-100"
          >
            Models of this family need {suggested[p.name]} here. Fill it in
          </button>
        )}
      </label>
      {p.names_file && (
        <BringAlong
          folder={p.names_file.folder}
          picked={picked[p.name]}
          onPick={(chosen) => pick(p, chosen)}
        />
      )}
      {onRead && p.names_file && !p.names_file.folder && !picked[p.name] &&
        (isText(currentValue(p)) ||
          (!currentValue(p) && WRITTEN_BY_HAND.includes(p.names_file.below))) && (
          <p className="mt-1.5 flex flex-wrap items-center gap-2 text-xs text-zinc-500">
            <button
              type="button"
              className="rounded border border-zinc-300 px-2 py-0.5 text-zinc-700 hover:bg-zinc-100"
              onClick={() => {
                const { below } = p.names_file!;
                onRead(`${below}${currentValue(p)}`, (path) => {
                  if (path.startsWith(below)) change(p.name, path.slice(below.length));
                });
              }}
            >
              {currentValue(p) ? "Open it" : "Write it here"}
            </button>
            <span>
              {currentValue(p)
                ? "to read it or to change it, or to write it when it is not there yet."
                : "when you have none yet."}
            </span>
          </p>
        )}
      {currentValue(p) === "" &&
        whenEmpty?.[p.name]?.((all) => fill(p.name, all))}
    </div>
  );

  return (
    /* Single column on purpose. This form lives in the Jobs page's 460px
       left track; lg:grid-cols-2 split that into two ~197px halves, leaving
       the rendered-config <pre> about 171px wide - ~23 monospace characters,
       with pre's no-wrap and no scroll affordance. "image:
       vllm/vllm-openai:v0.6.3" is 33. The preview exists to be read before
       money is spent, and it was unreadable at every real window size. */
    <div className="grid grid-cols-1 gap-6">
      <form onSubmit={handleSubmit} className="space-y-4">
        {shown.filter((p) => !folded.includes(p)).map(fieldFor)}
        {folded.length > 0 && (
          <details
            open={more}
            onToggle={(e) => setMore(e.currentTarget.open)}
            className="rounded border border-zinc-200 p-3"
          >
            <summary className="cursor-pointer text-xs font-medium text-zinc-600">
              More options ({folded.length})
              {changed > 0 && (
                <span className="ml-2 font-normal text-teal-700">{changed} set</span>
              )}
            </summary>
            <div className="mt-3 space-y-4">{folded.map(fieldFor)}</div>
          </details>
        )}
        {template.parameters.some((p) => p.names_file) && (
          <MoreFiles files={others} onChange={setOthers} />
        )}
        {children}
        <div className="pt-2">
          <button
            type="submit"
            disabled={submitting}
            className="rounded bg-zinc-900 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-zinc-800 disabled:opacity-50"
          >
            {submitting ? "Queueing..." : "Queue job"}
          </button>
          {progress && (
            <span className="ml-3 text-xs text-zinc-600">
              {progress}{" "}
              <button type="button" onClick={onStop} className="ml-1 underline">
                Stop
              </button>
            </span>
          )}
          {said}
        </div>
      </form>

      <div className="flex flex-col overflow-hidden rounded-lg border border-zinc-200 bg-[#09090b]">
        <div className="flex items-center justify-between border-b border-zinc-200 bg-zinc-100 px-3 py-2">
          {/* Sixty lines of a start script stood open below every form. */}
          <button
            type="button"
            aria-expanded={showsScript}
            onClick={() => onShowScript(!showsScript)}
            className="text-xs font-medium text-zinc-500 hover:text-zinc-900"
          >
            {showsScript ? "Hide what will run" : "Show what will run"}
          </button>
          <button
            type="button"
            onClick={() => onCopy(filledIn())}
            className="text-xs text-teal-700 hover:text-teal-800 transition-colors"
            title="A job of your own that begins as this one, to change and save. What you filled in becomes its defaults."
          >
            Make my own copy
          </button>
        </div>
        {(showsScript || renderError) && (
          <div className="relative flex-1 overflow-auto p-3 font-mono text-xs leading-relaxed">
            {missing ? (
              <p className="text-zinc-500">
                The config is shown here once this is filled in: {missing}.
              </p>
            ) : renderError ? (
              <p className="whitespace-pre-wrap text-amber-700">
                No preview: {renderError}
              </p>
            ) : renderedYaml ? (
              <pre className="text-[#e4e4e7]">
                {renderedYaml.split('\n').map((line, i) => {
                  const lineNum = i + 1;
                  const isHighlighted = focusedField && paramLineMapping[focusedField]?.includes(lineNum);
                  return (
                    <div
                      key={i}
                      className={`-mx-3 px-3 ${
                        isHighlighted ? "bg-teal-100 text-teal-900" : ""
                      }`}
                    >
                      {line}
                    </div>
                  );
                })}
              </pre>
            ) : (
              <div className="flex h-full items-center justify-center text-zinc-600">
                Loading preview...
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
