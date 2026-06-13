"use client"

import { useEffect, useRef, useState } from "react"
import {
  Gavel,
  ListChecks,
  FileText,
  Users,
  ArrowUp,
  Sparkles,
  Loader2,
} from "lucide-react"
import { cn } from "@/lib/utils"
import { askQuestion, type Meeting } from "@/lib/api"

type ChatMessage = {
  id: string
  role: "user" | "assistant"
  content: string
  loading?: boolean
}

type Suggestion = {
  id: string
  label: string
  icon: "gavel" | "checklist" | "summary" | "people"
}

const iconMap = {
  gavel: Gavel,
  checklist: ListChecks,
  summary: FileText,
  people: Users,
}

const suggestions: Suggestion[] = [
  { id: "s1", label: "Summarize the key outcomes", icon: "summary" },
  { id: "s2", label: "What decisions were made?", icon: "gavel" },
  { id: "s3", label: "List all action items", icon: "checklist" },
  { id: "s4", label: "Who attended this meeting?", icon: "people" },
]

// Fake waveform bars (static decoration — WaveSurfer comes next)
function Waveform() {
  const bars = Array.from({ length: 64 }, (_, i) => {
    let seed = (i * 9301 + 49297) % 233280
    return 0.25 + (seed / 233280) * 0.75
  })

  return (
    <div className="flex h-14 items-center gap-[3px]" aria-hidden="true">
      {bars.map((h, i) => (
        <span
          key={i}
          className="w-[3px] flex-1 rounded-full bg-primary/40"
          style={{ height: `${h * 100}%` }}
        />
      ))}
    </div>
  )
}

export function CenterPanel({ meeting }: { meeting: Meeting | null }) {
  const [input, setInput] = useState("")
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [isAsking, setIsAsking] = useState(false)
  const scrollRef = useRef<HTMLDivElement>(null)

  // ✅ Fix 1: Reset chat when meeting changes
  useEffect(() => {
    setMessages([])
    setInput("")
    setIsAsking(false)
  }, [meeting?.meeting_id])

  // ✅ Fix 2: Auto scroll to bottom when messages change
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight
    }
  }, [messages])

  async function send(text: string) {
    if (!text.trim() || isAsking || !meeting) return

    const userMsg: ChatMessage = {
      id: `u${Date.now()}`,
      role: "user",
      content: text.trim(),
    }
    const loadingMsg: ChatMessage = {
      id: `a${Date.now()}`,
      role: "assistant",
      content: "",
      loading: true,
    }

    setMessages((prev) => [...prev, userMsg, loadingMsg])
    setInput("")
    setIsAsking(true)

    try {
      const result = await askQuestion(meeting.meeting_id, text.trim())
      setMessages((prev) =>
        prev.map((m) =>
          m.id === loadingMsg.id
            ? { ...m, content: result.answer, loading: false }
            : m
        )
      )
    } catch {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === loadingMsg.id
            ? { ...m, content: "Sorry, something went wrong. Please try again.", loading: false }
            : m
        )
      )
    } finally {
      setIsAsking(false)
    }
  }

  if (!meeting) {
    return (
      <section className="flex h-full items-center justify-center">
        <p className="text-sm text-muted-foreground">Select a meeting to get started</p>
      </section>
    )
  }

  return (
    <section className="flex h-full flex-col">
      {/* Audio player header */}
      <div className="sticky top-0 z-10 border-b border-border/60 bg-background/70 px-6 py-4 backdrop-blur-xl">
        <div className="rounded-2xl border border-border/70 bg-card/60 p-4 shadow-lg shadow-black/20">
          <div className="flex items-center justify-between gap-4">
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold text-foreground">
                {meeting.filename}
              </p>
              <p className="text-xs text-muted-foreground">
                {new Date(meeting.uploaded_at).toLocaleDateString("en-IN", {
                  day: "numeric", month: "short", year: "numeric",
                })}
              </p>
            </div>
            <span className="text-xs text-muted-foreground border border-border/50 rounded-lg px-2 py-1">
              {meeting.filename.split(".").pop()?.toUpperCase()}
            </span>
          </div>
          <div className="mt-3">
            <Waveform />
          </div>
        </div>
      </div>

      {/* Chat area */}
      <div
        ref={scrollRef}
        className="flex-1 overflow-y-auto px-6 py-8"
      >
        {messages.length === 0 ? (
          <div className="mx-auto flex max-w-2xl flex-col items-center text-center">
            <div className="flex size-14 items-center justify-center rounded-2xl bg-primary/15 ring-1 ring-inset ring-primary/30">
              <Sparkles className="size-6 text-primary" aria-hidden="true" />
            </div>
            <h2 className="mt-5 text-balance text-2xl font-semibold tracking-tight text-foreground">
              Ask anything about this meeting
            </h2>
            <p className="mt-2 max-w-md text-pretty text-sm leading-relaxed text-muted-foreground">
              MeetingMemory has analyzed the full recording. Pick a prompt below
              or type your own question.
            </p>

            <div className="mt-8 grid w-full gap-3 sm:grid-cols-2">
              {suggestions.map((s) => {
                const Icon = iconMap[s.icon]
                return (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => send(s.label)}
                    disabled={isAsking}
                    className="group flex items-center gap-3 rounded-xl border border-border/70 bg-card/50 px-4 py-3.5 text-left text-sm font-medium text-foreground transition-all duration-300 hover:-translate-y-0.5 hover:border-primary/50 hover:bg-card hover:shadow-[0_0_28px_-8px] hover:shadow-primary/40 disabled:opacity-50"
                  >
                    <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
                      <Icon className="size-4" aria-hidden="true" />
                    </span>
                    {s.label}
                  </button>
                )
              })}
            </div>
          </div>
        ) : (
          <div className="mx-auto flex max-w-2xl flex-col gap-5">
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={cn(
                  "flex",
                  msg.role === "user" ? "justify-end" : "justify-start"
                )}
              >
                <div
                  className={cn(
                    "max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed",
                    msg.role === "user"
                      ? "bg-primary text-primary-foreground"
                      : "border border-border/70 bg-card/70 text-foreground",
                  )}
                >
                  {msg.loading ? (
                    <div className="flex items-center gap-2 text-muted-foreground">
                      <Loader2 className="size-4 animate-spin" />
                      <span>Thinking…</span>
                    </div>
                  ) : (
                    msg.content
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Input bar */}
      <div className="px-6 pb-6">
        <form
          onSubmit={(e) => { e.preventDefault(); send(input) }}
          className="mx-auto flex max-w-2xl items-center gap-2 rounded-2xl border border-border/70 bg-card/60 px-3 py-2 shadow-lg shadow-black/20 backdrop-blur-xl transition-all duration-300 focus-within:border-primary/50 focus-within:ring-2 focus-within:ring-primary/20"
        >
          <Sparkles className="ml-1 size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask about this meeting…"
            disabled={isAsking}
            className="flex-1 bg-transparent py-2 text-sm text-foreground placeholder:text-muted-foreground outline-none disabled:opacity-50"
          />
          <button
            type="submit"
            disabled={!input.trim() || isAsking}
            className={cn(
              "flex size-9 items-center justify-center rounded-xl transition-all duration-300",
              input.trim() && !isAsking
                ? "bg-primary text-primary-foreground shadow-[0_0_20px_-4px] shadow-primary/60 hover:scale-105"
                : "bg-muted/50 text-muted-foreground",
            )}
          >
            {isAsking ? (
              <Loader2 className="size-4 animate-spin" />
            ) : (
              <ArrowUp className="size-4" />
            )}
          </button>
        </form>
      </div>
    </section>
  )
}
