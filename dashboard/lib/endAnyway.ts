import { ask } from "@/components/Ask";
import { ApiError } from "@/lib/api";
import { jobTitle } from "@/lib/jobGoals";

// What somebody else started, an agent with a token of its own for example,
// is only ended by whoever names them (confirm_owner). The page showed that
// refusal and had no way to answer it, so the machine could not be ended here.

// Asked once for each: a termination can be sent again, after the question
// about the home folder for example. A yes to a restart is no yes to an end.
const agreed = new Map<string, string>();

// Runs `end`, and once more with the owner's name after a yes. null: left alone.
export async function endAnyway<T>(
  id: string,
  end: (confirmOwner: string) => Promise<T>,
  verb: "End" | "Restart" = "End",
): Promise<T | null> {
  const key = `${verb} ${id}`;
  try {
    return await end(agreed.get(key) ?? "");
  } catch (err) {
    const said = err instanceof ApiError ? err.body : undefined;
    const owner = said?.owner;
    if (!said?.refused || typeof owner !== "string") throw err;
    const yes = await ask({
      title: `${verb} what ${owner} started?`,
      text:
        // A job's is the name of its template.
        (said.purpose ? `It is described as: ${jobTitle(String(said.purpose))}. ` : "") +
        `You did not start it. ` +
        (verb === "End"
          ? `If it looks idle, it may still be loading a model, so ask `
          : `What runs on it stops, so ask `) +
        `${owner} first if you can.`,
      action: `${verb} it anyway`,
      no: "Leave it",
    });
    if (!yes) return null;
    agreed.set(key, owner);
    return end(owner);
  }
}
