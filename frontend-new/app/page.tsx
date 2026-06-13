"use client"

import { useEffect, useState } from "react"
import type { FormEvent } from "react"
import { LeftSidebar } from "@/components/meeting-memory/left-sidebar"
import { CenterPanel } from "@/components/meeting-memory/center-panel"
import { RightPanel } from "@/components/meeting-memory/right-panel"
import {
  clearToken,
  fetchCurrentUser,
  fetchMeetings,
  getToken,
  login,
  signup,
  type Meeting,
  type User,
} from "@/lib/api"

function AuthScreen({ onAuthed }: { onAuthed: (user: User) => void }) {
  const [mode, setMode] = useState<"login" | "signup">("login")
  const [email, setEmail] = useState("")
  const [password, setPassword] = useState("")
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setLoading(true)
    setError(null)

    try {
      const result =
        mode === "login"
          ? await login(email, password)
          : await signup(email, password)
      onAuthed(result.user)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed")
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="flex h-screen w-full items-center justify-center bg-background px-4 text-foreground">
      <form
        onSubmit={submit}
        className="w-full max-w-sm rounded-2xl border border-border/70 bg-card/70 p-6 shadow-2xl shadow-black/30"
      >
        <div className="mb-6">
          <p className="text-sm font-semibold text-foreground">MeetingMemory</p>
          <h1 className="mt-2 text-2xl font-semibold tracking-tight">
            {mode === "login" ? "Welcome back" : "Create your account"}
          </h1>
          <p className="mt-1 text-sm text-muted-foreground">
            {mode === "login"
              ? "Log in to access your meetings."
              : "Sign up to start saving meeting memories."}
          </p>
        </div>

        <div className="flex flex-col gap-3">
          <label className="flex flex-col gap-1.5 text-sm">
            Email
            <input
              type="email"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              className="rounded-xl border border-border/70 bg-input/60 px-3 py-2.5 text-foreground outline-none focus:border-primary/60"
              placeholder="you@example.com"
              required
            />
          </label>

          <label className="flex flex-col gap-1.5 text-sm">
            Password
            <input
              type="password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              className="rounded-xl border border-border/70 bg-input/60 px-3 py-2.5 text-foreground outline-none focus:border-primary/60"
              placeholder="At least 8 characters"
              minLength={8}
              required
            />
          </label>
        </div>

        {error && (
          <p className="mt-4 rounded-xl border border-destructive/40 bg-destructive/10 px-3 py-2 text-sm text-destructive">
            {error}
          </p>
        )}

        <button
          type="submit"
          disabled={loading}
          className="mt-5 w-full rounded-xl bg-primary px-4 py-2.5 text-sm font-medium text-primary-foreground transition-opacity disabled:opacity-60"
        >
          {loading ? "Please wait..." : mode === "login" ? "Log in" : "Sign up"}
        </button>

        <button
          type="button"
          onClick={() => {
            setMode(mode === "login" ? "signup" : "login")
            setError(null)
          }}
          className="mt-4 w-full text-sm text-muted-foreground hover:text-foreground"
        >
          {mode === "login"
            ? "Need an account? Sign up"
            : "Already have an account? Log in"}
        </button>
      </form>
    </main>
  )
}

export default function Page() {
  const [user, setUser] = useState<User | null>(null)
  const [meetings, setMeetings] = useState<Meeting[]>([])
  const [activeId, setActiveId] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  // Load meetings from backend on first render
  useEffect(() => {
    boot()
  }, [])

  async function boot() {
    const token = getToken()
    if (!token) {
      setLoading(false)
      return
    }

    try {
      const currentUser = await fetchCurrentUser()
      setUser(currentUser)
      await loadMeetings()
    } catch {
      clearToken()
      setUser(null)
    } finally {
      setLoading(false)
    }
  }

  async function handleAuthed(nextUser: User) {
    setUser(nextUser)
    await loadMeetings()
  }

  function handleLogout() {
    clearToken()
    setUser(null)
    setMeetings([])
    setActiveId(null)
    setError(null)
  }

  async function loadMeetings() {
    try {
      setLoading(true)
      setError(null)
      const data = await fetchMeetings()
      setMeetings(data)
      // Auto-select the first meeting
      setActiveId(data.length > 0 ? data[0].meeting_id : null)
    } catch (err) {
      const message = err instanceof Error ? err.message : ""
      if (message === "Authentication required") {
        setUser(null)
        setError(null)
      } else {
        setError("Could not connect to backend. Make sure FastAPI is running on port 8000.")
      }
    } finally {
      setLoading(false)
    }
  }

  const activeMeeting = meetings.find((m) => m.meeting_id === activeId) ?? null

  // ── Loading state ──────────────────────────────────────────────────────────
  if (loading) {
    return (
      <main className="flex h-screen w-full items-center justify-center bg-background">
        <div className="flex flex-col items-center gap-4">
          <div className="size-10 animate-spin rounded-full border-4 border-primary border-t-transparent" />
          <p className="text-sm text-muted-foreground">Loading meetings...</p>
        </div>
      </main>
    )
  }

  if (!user) {
    return <AuthScreen onAuthed={handleAuthed} />
  }

  // ── Error state ────────────────────────────────────────────────────────────
  if (error) {
    return (
      <main className="flex h-screen w-full items-center justify-center bg-background">
        <div className="flex flex-col items-center gap-4 rounded-xl border border-destructive/40 bg-destructive/10 p-8 text-center max-w-md">
          <p className="text-sm font-medium text-destructive">{error}</p>
          <button
            onClick={loadMeetings}
            className="rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground"
          >
            Retry
          </button>
        </div>
      </main>
    )
  }

  // ── Empty state — no meetings yet ──────────────────────────────────────────
  if (meetings.length === 0) {
    return (
      <main className="relative h-screen w-full overflow-hidden bg-background text-foreground">
        <div
          className="pointer-events-none absolute -top-40 left-1/3 h-96 w-96 rounded-full bg-primary/20 blur-[140px]"
          aria-hidden="true"
        />
        <div className="relative z-10 grid h-full min-h-0 grid-cols-1 lg:grid-cols-[300px_minmax(0,1fr)] xl:grid-cols-[300px_minmax(0,1fr)_340px]">
          <div className="hidden min-h-0 lg:block">
            <LeftSidebar
              meetings={[]}
              activeId={null}
              onSelect={() => {}}
              onMeetingsChange={loadMeetings}
            />
          </div>
          <button
            type="button"
            onClick={handleLogout}
            className="absolute right-4 top-4 rounded-lg border border-border/70 bg-card/80 px-3 py-1.5 text-xs text-muted-foreground hover:text-foreground"
          >
            Log out
          </button>
          <div className="flex items-center justify-center">
            <div className="flex flex-col items-center gap-4 text-center">
              <p className="text-lg font-semibold text-foreground">No meetings yet</p>
              <p className="text-sm text-muted-foreground">
                Upload your first meeting recording to get started.
              </p>
            </div>
          </div>
        </div>
      </main>
    )
  }

  // ── Main layout ────────────────────────────────────────────────────────────
  return (
    <main className="relative h-screen w-full overflow-hidden bg-background text-foreground">
      {/* Ambient glow */}
      <div
        className="pointer-events-none absolute -top-40 left-1/3 h-96 w-96 rounded-full bg-primary/20 blur-[140px]"
        aria-hidden="true"
      />
      <button
        type="button"
        onClick={handleLogout}
        className="absolute right-4 top-4 z-20 rounded-lg border border-border/70 bg-card/80 px-3 py-1.5 text-xs text-muted-foreground hover:text-foreground"
      >
        Log out
      </button>

      <div className="relative z-10 grid h-full min-h-0 grid-cols-1 lg:grid-cols-[300px_minmax(0,1fr)] xl:grid-cols-[300px_minmax(0,1fr)_340px]">
        {/* Left — hidden on small screens */}
        <div className="hidden min-h-0 lg:block">
          <LeftSidebar
            meetings={meetings}
            activeId={activeId}
            onSelect={setActiveId}
            onMeetingsChange={loadMeetings}
          />
        </div>

        {/* Center */}
        {activeMeeting && (
          <CenterPanel meeting={activeMeeting} />
        )}

        {/* Right — only on xl */}
        <div className="hidden min-h-0 xl:block">
          {activeMeeting && <RightPanel meeting={activeMeeting} />}
        </div>
      </div>
    </main>
  )
}
