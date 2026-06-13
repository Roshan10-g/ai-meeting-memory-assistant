export type Meeting = {
  id: string
  title: string
  date: string
  duration: string
  format: string
  participants: number
}

export type Decision = {
  id: string
  title: string
  detail: string
  tag: string
}

export type ActionItem = {
  id: string
  task: string
  owner: string
  priority: "High" | "Medium" | "Low"
  due: string
}

export type Suggestion = {
  id: string
  label: string
  icon: "gavel" | "checklist" | "summary" | "people"
}

export const meetings: Meeting[] = [
  {
    id: "m1",
    title: "Q3 Product Roadmap Sync",
    date: "May 30, 2026",
    duration: "48m",
    format: "MP3",
    participants: 6,
  },
  {
    id: "m2",
    title: "Design System Review",
    date: "May 28, 2026",
    duration: "1h 12m",
    format: "WAV",
    participants: 4,
  },
  {
    id: "m3",
    title: "Investor Update Prep",
    date: "May 26, 2026",
    duration: "34m",
    format: "M4A",
    participants: 3,
  },
  {
    id: "m4",
    title: "Engineering Standup",
    date: "May 25, 2026",
    duration: "22m",
    format: "MP3",
    participants: 8,
  },
  {
    id: "m5",
    title: "Customer Discovery Call",
    date: "May 22, 2026",
    duration: "51m",
    format: "MP3",
    participants: 2,
  },
  {
    id: "m6",
    title: "Marketing Launch Plan",
    date: "May 20, 2026",
    duration: "1h 05m",
    format: "WAV",
    participants: 5,
  },
]

export const summary = {
  overview:
    "The team aligned on the Q3 product roadmap, prioritizing the new collaboration workspace and the AI summarization engine over the analytics dashboard. Engineering raised concerns about timeline feasibility, and the group agreed to move the dashboard to Q4 in favor of shipping the workspace beta by mid-August.",
  highlights: [
    "Collaboration workspace promoted to top priority for Q3.",
    "AI summarization engine to ship behind a feature flag first.",
    "Analytics dashboard deferred to Q4 to protect the timeline.",
    "Hiring two backend engineers approved to de-risk delivery.",
  ],
}

export const decisions: Decision[] = [
  {
    id: "d1",
    title: "Ship workspace beta by August 15",
    detail: "Beta will roll out to 200 design partners behind an invite gate.",
    tag: "Roadmap",
  },
  {
    id: "d2",
    title: "Defer analytics dashboard to Q4",
    detail: "Reallocating two engineers from analytics to the workspace team.",
    tag: "Resourcing",
  },
  {
    id: "d3",
    title: "Adopt feature-flag rollout strategy",
    detail: "All Q3 features launch behind flags for staged exposure.",
    tag: "Tech Stack",
  },
]

export const actionItems: ActionItem[] = [
  {
    id: "a1",
    task: "Draft the workspace beta invite criteria",
    owner: "Priya",
    priority: "High",
    due: "Jun 3",
  },
  {
    id: "a2",
    task: "Open two backend engineering reqs",
    owner: "Marcus",
    priority: "High",
    due: "Jun 5",
  },
  {
    id: "a3",
    task: "Update the Q3 roadmap deck for leadership",
    owner: "Dana",
    priority: "Medium",
    due: "Jun 8",
  },
  {
    id: "a4",
    task: "Spec the feature-flag service requirements",
    owner: "Leo",
    priority: "Low",
    due: "Jun 12",
  },
]

export const suggestions: Suggestion[] = [
  { id: "s1", label: "Summarize the key outcomes", icon: "summary" },
  { id: "s2", label: "What decisions were made?", icon: "gavel" },
  { id: "s3", label: "List all action items", icon: "checklist" },
  { id: "s4", label: "Who attended this meeting?", icon: "people" },
]
