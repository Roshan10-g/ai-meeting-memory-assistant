"use client"

import { useEffect, useRef, useState } from "react"
import { AudioLines, Plus, Search, Clock, Users, ChevronDown, X, Trash2 } from "lucide-react"
import { cn } from "@/lib/utils"
import type { Meeting } from "@/lib/api"
import { UploadDialog } from "./upload-dialog"

type LeftSidebarProps = {
  meetings: Meeting[]
  activeId: string | null
  onSelect: (id: string) => void
  onMeetingsChange: () => void
  onDelete?: (id: string) => void   // ← new optional prop
}

function displayName(filename: string) {
  return filename.replace(/\.[^/.]+$/, "")
}

function formatDate(iso: string) {
  return new Date(iso).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
  })
}

export function LeftSidebar({ meetings, activeId, onSelect, onMeetingsChange, onDelete }: LeftSidebarProps) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState("")
  const [uploadOpen, setUploadOpen] = useState(false)
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const containerRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  const activeMeeting = meetings.find((m) => m.meeting_id === activeId) ?? null
  const filtered = meetings.filter((m) =>
    displayName(m.filename).toLowerCase().includes(query.toLowerCase())
  )

  useEffect(() => {
    if (!open) return
    function handle(e: MouseEvent) {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    document.addEventListener("mousedown", handle)
    return () => document.removeEventListener("mousedown", handle)
  }, [open])

  function openSearch() {
    setOpen(true)
    requestAnimationFrame(() => inputRef.current?.focus())
  }

  function handleSelect(id: string) {
    onSelect(id)
    setOpen(false)
    setQuery("")
  }

  function handleUploadDone() {
    setUploadOpen(false)
    onMeetingsChange()
  }

  async function handleDelete(e: React.MouseEvent, id: string) {
    // Stop the click from also selecting the meeting
    e.stopPropagation()

    if (!window.confirm("Delete this meeting? This cannot be undone.")) return

    setDeletingId(id)
    try {
     const token = localStorage.getItem("meeting_memory_token")
      console.log("[delete] token:", token)
      console.log("[delete] url:", `/meetings/${id}`)
      const res = await fetch(`/meetings/${id}`, {
        method: "DELETE",
        headers: { Authorization: `Bearer ${token}` },
      })
      if (!res.ok){
          const body = await res.json().catch(() => ({ detail: res.statusText }))
          console.error("[delete] status:", res.status, "body:", body)
          alert(`Delete failed: ${res.status} — ${body?.detail}`)
        throw new Error(body?.detail ?? "Delete failed")
      }

      // If we deleted the active meeting, clear selection
      if (id === activeId) onSelect("")
      onMeetingsChange()
    } catch (err) {
      console.error(err)
      alert("Failed to delete meeting. Please try again.")
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <aside className="flex h-full w-full flex-col gap-5 border-r border-border/60 bg-sidebar/60 px-4 py-5 backdrop-blur-xl">
      {/* Brand */}
      <div className="flex items-center gap-3 px-2">
        <div className="flex size-9 items-center justify-center rounded-xl bg-primary/15 ring-1 ring-inset ring-primary/30">
          <AudioLines className="size-5 text-primary" aria-hidden="true" />
        </div>
        <div className="leading-tight">
          <p className="text-sm font-semibold tracking-tight text-foreground">MeetingMemory</p>
          <p className="text-xs text-muted-foreground">AI Meeting Intelligence</p>
        </div>
      </div>

      {/* Upload button */}
      <button
        type="button"
        onClick={() => setUploadOpen(true)}
        className="group flex items-center justify-center gap-2 rounded-xl border border-primary/40 bg-primary/10 px-4 py-2.5 text-sm font-medium text-foreground transition-all duration-300 hover:border-primary/60 hover:bg-primary/20 hover:shadow-[0_0_24px_-4px] hover:shadow-primary/40"
      >
        <Plus className="size-4 text-primary transition-transform duration-300 group-hover:rotate-90" aria-hidden="true" />
        Upload Meeting
      </button>

      {/* Search / meeting switcher */}
      <div ref={containerRef} className="relative">
        {!open ? (
          <button
            type="button"
            onClick={openSearch}
            className="group flex w-full items-center gap-3 rounded-xl border border-border/70 bg-input/40 px-3 py-2.5 text-left text-sm text-muted-foreground transition-all duration-300 hover:border-primary/40 hover:bg-input/60"
            aria-expanded={open}
          >
            <Search className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
            <span className="flex-1 truncate text-foreground/90">
              {activeMeeting ? displayName(activeMeeting.filename) : "Select a meeting"}
            </span>
            <ChevronDown className="size-4 shrink-0 text-muted-foreground transition-transform duration-300 group-hover:text-foreground" aria-hidden="true" />
          </button>
        ) : (
          <>
            <div className="relative">
              <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden="true" />
              <input
                ref={inputRef}
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Escape" && setOpen(false)}
                placeholder="Search meetings"
                className="w-full rounded-xl border border-primary/50 bg-input/60 py-2.5 pl-9 pr-9 text-sm text-foreground placeholder:text-muted-foreground outline-none ring-2 ring-primary/20 transition-all duration-300"
              />
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="absolute right-2.5 top-1/2 flex size-5 -translate-y-1/2 items-center justify-center rounded-md text-muted-foreground transition-colors hover:text-foreground"
                aria-label="Close search"
              >
                <X className="size-4" aria-hidden="true" />
              </button>
            </div>

            {/* Expanded results panel */}
            <div className="absolute left-0 right-0 top-full z-30 mt-2 max-h-[60vh] overflow-y-auto rounded-2xl border border-border/70 bg-popover/95 p-2 shadow-2xl shadow-black/40 backdrop-blur-xl">
              <div className="flex items-center justify-between px-2 py-1.5">
                <span className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
                  {query ? "Results" : "Recent"}
                </span>
                <span className="text-xs text-muted-foreground">{filtered.length}</span>
              </div>

              {filtered.length === 0 ? (
                <p className="px-3 py-6 text-center text-sm text-muted-foreground">No meetings found.</p>
              ) : (
                <div className="flex flex-col gap-1.5">
                  {filtered.map((m) => {
                    const active = m.meeting_id === activeId
                    const isDeleting = deletingId === m.meeting_id
                    return (
                      <button
                        key={m.meeting_id}
                        type="button"
                        onClick={() => handleSelect(m.meeting_id)}
                        disabled={isDeleting}
                        className={cn(
                          "group relative overflow-hidden rounded-xl border px-3 py-2.5 text-left transition-all duration-200",
                          active
                            ? "border-primary/40 bg-primary/10"
                            : "border-transparent hover:border-border hover:bg-card/80",
                          isDeleting && "opacity-50",
                        )}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <p className="truncate text-sm font-medium text-foreground/90">
                            {displayName(m.filename)}
                          </p>
                          {/* Delete button — only visible on hover */}
                          <span
                            role="button"
                            aria-label={`Delete ${displayName(m.filename)}`}
                            onClick={(e) => handleDelete(e, m.meeting_id)}
                            className={cn(
                              "shrink-0 rounded-md p-1 text-muted-foreground transition-all duration-200",
                              "opacity-0 group-hover:opacity-100",
                              "hover:bg-destructive/15 hover:text-destructive",
                              isDeleting && "pointer-events-none",
                            )}
                          >
                            <Trash2 className="size-3.5" aria-hidden="true" />
                          </span>
                        </div>
                        <div className="mt-1.5 flex items-center gap-3 text-xs text-muted-foreground">
                          <span>{formatDate(m.uploaded_at)}</span>
                          <span className="flex items-center gap-1">
                            <Users className="size-3" aria-hidden="true" />
                            {m.summary?.participants?.length ?? 0} participants
                          </span>
                        </div>
                      </button>
                    )
                  })}
                </div>
              )}
            </div>
          </>
        )}
      </div>

      {/* Active meeting detail card */}
      {activeMeeting && (
        <>
          <div className="flex items-center justify-between px-2 pt-1">
            <span className="text-xs font-medium uppercase tracking-wider text-muted-foreground">Now Viewing</span>
            {/* Delete button for the active meeting */}
            <button
              type="button"
              aria-label="Delete this meeting"
              onClick={(e) => handleDelete(e, activeMeeting.meeting_id)}
              disabled={deletingId === activeMeeting.meeting_id}
              className={cn(
                "flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-muted-foreground transition-all duration-200",
                "hover:bg-destructive/15 hover:text-destructive",
                deletingId === activeMeeting.meeting_id && "opacity-50 pointer-events-none",
              )}
            >
              <Trash2 className="size-3" aria-hidden="true" />
              {deletingId === activeMeeting.meeting_id ? "Deleting…" : "Delete"}
            </button>
          </div>

          <div className="relative overflow-hidden rounded-xl border border-primary/40 bg-primary/10 px-4 py-3">
            <span
              className="absolute inset-y-2 left-0 w-0.5 rounded-full bg-primary shadow-[0_0_12px] shadow-primary/60"
              aria-hidden="true"
            />
            <p className="truncate text-sm font-medium text-foreground">
              {displayName(activeMeeting.filename)}
            </p>
            <div className="mt-2 flex flex-wrap items-center gap-3 text-xs text-muted-foreground">
              <span>{formatDate(activeMeeting.uploaded_at)}</span>
              <span className="flex items-center gap-1">
                <Users className="size-3" />
                {activeMeeting.summary?.participants?.length ?? 0}
              </span>
              {activeMeeting.summary?.participants?.length > 0 && (
                <span className="flex items-center gap-1">
                  <Clock className="size-3" />
                  {activeMeeting.summary.key_points?.length ?? 0} key points
                </span>
              )}
            </div>
          </div>
        </>
      )}

      <div className="mt-auto px-2">
        <p className="text-xs text-muted-foreground">
          {meetings.length} meeting{meetings.length !== 1 ? "s" : ""} analyzed
        </p>
      </div>

      <UploadDialog
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onUploadComplete={handleUploadDone}
      />
    </aside>
  )
}
