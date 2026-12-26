import { ask } from "@/components/Ask";
import { ApiError } from "@/lib/api";

// What somebody else launched, an agent with a token of its own for example,
// is only ended by whoever names them (confirm_owner). The page showed that
// refusal and had no way to answer it, so the machine could not be ended here.

// Asked once for each: a termination can be sent again, after the question
// about the home folder for example.
const agreed = new Map<string, string>();

// Runs `end`, and once more with the owner's name after a yes. null: left alone.
export async function endAnyway<T>(
  id: string,
  end: (confirmOwner: string) => Promise<T>,
): Promise<T | null> {
  try {
    return await end(agreed.get(id) ?? "");
  } catch (err) {
    const said = err instanceof ApiError ? err.body : undefined;
    const owner = said?.owner;
    if (!said?.refused || typeof owner !== "string") throw err;
    const yes = await ask({
      title: `End what ${owner} launched?`,
      text:
        (said.purpose ? `It is described as: ${said.purpose}. ` : "") +
        `You did not launch it. If it looks idle, it may still be loading a ` +
        `model, so ask ${owner} first if you can.`,
      action: "End it anyway",
      no: "Leave it",
    });
    if (!yes) return null;
    agreed.set(id, owner);
    return end(owner);
  }
}
