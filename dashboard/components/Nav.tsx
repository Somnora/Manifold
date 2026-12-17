"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

// Grouped by frequency of use: everyday driving · the agent surface ·
// occasional reference. A thin divider separates each cluster.
//
// Phase 38 consolidation: Hub merged into Autopilot (brains + approvals live
// where runs start; the local terminal became the header drawer), and Agent
// Activity merged into History as the Activity page's audit tab. Old URLs
// still work via redirect stubs.
const groups = [
  [
    { href: "/", label: "Instances" },
    { href: "/models", label: "Models" },
    { href: "/jobs", label: "Jobs" },
    { href: "/storage", label: "Storage" },
  ],
  [
    { href: "/workbench", label: "Workbench" },
    { href: "/autopilot", label: "Autopilot" },
  ],
  [
    { href: "/history", label: "Activity" },
    { href: "/settings", label: "Settings" },
  ],
];

export function Nav() {
  const pathname = usePathname();
  return (
    <nav className="flex flex-wrap items-center gap-0.5 text-sm">
      {groups.map((group, gi) => (
        <div key={gi} className="flex items-center gap-0.5">
          {gi > 0 && <span className="mx-1 h-4 w-px bg-zinc-300" />}
          {group.map(({ href, label }) => {
            const active = pathname === href;
            return (
              <Link
                key={href}
                href={href}
                data-demo-target
                data-demo-label={`${label} page`}
                className={`whitespace-nowrap rounded px-2.5 py-1.5 text-[13px] ${
                  active
                    ? "bg-zinc-900 font-medium text-white"
                    : "text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900"
                }`}
              >
                {label}
              </Link>
            );
          })}
        </div>
      ))}
    </nav>
  );
}
