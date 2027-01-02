import type { ManagedLocalRunner } from "@/lib/api";
import { formatBytes } from "@/lib/format";

/** Is the model of this one still on its way to this computer? */
export const isComing = ({ download }: Pick<ManagedLocalRunner, "download">) =>
  !!download && download.bytes_done < download.total_bytes;

// Why a model that Manifold runs on this computer does not answer yet. Its program
// says nothing while it downloads; the backend looks at what has arrived.
export function WhyItLoads({
  runner: { engine, model, download },
}: {
  runner: Pick<ManagedLocalRunner, "engine" | "model" | "download">;
}) {
  if (!download)
    return (
      <>
        {model.includes("/")
          ? "A model that is not on this computer yet is downloaded first. That can take minutes, and nobody can say how far it is."
          : "It is being loaded into memory."}
      </>
    );
  if (!isComing({ download }))
    return <>It is on this computer, and is being loaded into memory.</>;
  const { bytes_done, total_bytes } = download;
  return (
    <>
      {bytes_done
        ? `It is being downloaded: ${formatBytes(bytes_done)} of ${formatBytes(total_bytes)}.`
        : `It is being downloaded, ${formatBytes(total_bytes)} in all. Nothing of it is on the disk yet.`}{" "}
      It stays on this computer, so the next start is
      much faster.
      {engine === "mlx" &&
        " Let it finish: if it is stopped before that, MLX begins again from the start."}
      <progress
        aria-label="Downloaded"
        value={bytes_done}
        max={total_bytes}
        className="mt-1.5 block h-1.5 w-full max-w-md accent-teal-600"
      />
    </>
  );
}
