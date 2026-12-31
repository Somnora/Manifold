// What takes a model takes its name on Hugging Face, "Qwen/Qwen3-8B". Whoever has the
// page open copies the link instead, so a link becomes the name while it is pasted.
// The backend refuses what stays a link (another branch, one file, a dataset) and says
// what to write (backend/app/hub_links.py).

const LINK =
  /^\s*(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/([\w.-]+\/[\w.:-]+)(?:\/(?:tree|blob|resolve)\/main(?:\/[^?#]*)?)?\/?(?:[?#].*)?\s*$/i;
const NO_MODEL = /^(blog|collections|datasets|docs|models|papers|spaces)\//;

/** The model's name if this is a link to it, else the text as it is. For a field, while
 *  somebody types in it. */
export function nameFromLink(text: string): string {
  const name = LINK.exec(text)?.[1];
  return name && !NO_MODEL.test(name) && !/\.gguf([?#]|\s*$)/i.test(text) ? name : text;
}

/** The same for what is sent, without what a copied line has around it: a server once
 *  failed over a trailing ";". */
export const modelName = (text: string) =>
  nameFromLink(text).trim().replace(/[;,\s/]+$/, "");

/** A model as a person says it. What a session or a run holds is what a request needs:
 *  "local:llamacpp-lr_1a2b3c4d/org/model", or "local:ollama/model". */
export function modelWords(ref: string): string {
  const [, server, model] = /^local:([^/]+)\/(.+)$/.exec(ref) ?? [];
  if (!model) return ref;
  return `${model} on ${/^(mlx|llamacpp)-lr_/.test(server) ? "this computer" : server}`;
}
