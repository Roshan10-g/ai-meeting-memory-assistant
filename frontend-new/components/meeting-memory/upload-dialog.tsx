"use client"

import { useEffect, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { UploadCloud, X, FileAudio, CheckCircle2, Sparkles, Loader2, AlertCircle } from "lucide-react"
import { cn } from "@/lib/utils"
import { uploadMeeting } from "@/lib/api"

type UploadDialogProps = {
  open: boolean
  onClose: () => void
  onUploadComplete: () => void
}

type Phase = "idle" | "uploading" | "analyzing" | "done" | "error"

export function UploadDialog({ open, onClose, onUploadComplete }: UploadDialogProps) {
  const [phase, setPhase]       = useState<Phase>("idle")
  const [progress, setProgress] = useState(0)
  const [fileName, setFileName] = useState("")
  const [dragging, setDragging] = useState(false)
  const [mounted, setMounted]   = useState(false)
  const [errorMsg, setErrorMsg] = useState("")

  const inputRef = useRef<HTMLInputElement>(null)
  const xhrRef   = useRef<XMLHttpRequest | null>(null)  // ← holds active XHR for cancel

  useEffect(() => setMounted(true), [])

  // Reset state when dialog closes
  useEffect(() => {
    if (!open) {
      const t = setTimeout(() => {
        setPhase("idle")
        setProgress(0)
        setFileName("")
        setDragging(false)
        setErrorMsg("")
      }, 200)
      return () => clearTimeout(t)
    }
  }, [open])

  // Close on Escape — only when idle/done/error, not while busy
  useEffect(() => {
    if (!open) return
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape" && phase !== "uploading" && phase !== "analyzing") onClose()
    }
    document.addEventListener("keydown", onKey)
    return () => document.removeEventListener("keydown", onKey)
  }, [open, phase, onClose])

  // Cancel in-flight XHR and go back to idle
  function handleCancel() {
    if (xhrRef.current) {
      xhrRef.current.abort()   // triggers xhr "abort" event → rejects promise with "cancelled"
      xhrRef.current = null
    }
    setPhase("idle")
    setProgress(0)
    setFileName("")
  }

  async function startUpload(file: File) {
    setFileName(file.name)
    setPhase("uploading")
    setProgress(0)

    try {
      await uploadMeeting(
        file,
        (percent) => {
          setProgress(percent)
          if (percent >= 100) setPhase("analyzing")
        },
        xhrRef,   // ← pass ref so uploadMeeting can expose xhr.abort()
      )
      setPhase("done")
    } catch (err) {
      // "cancelled" is not a real error — user clicked cancel, go back to idle
      if (err instanceof Error && err.message === "cancelled") {
        setPhase("idle")
        return
      }
      setPhase("error")
      setErrorMsg(err instanceof Error ? err.message : "Something went wrong. Please try again.")
    }
  }

  function handleFiles(files: FileList | null) {
    if (!files || files.length === 0) return
    startUpload(files[0])
  }

  if (!open || !mounted) return null

  const busy = phase === "uploading" || phase === "analyzing"

  return createPortal(
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      {/* Backdrop — click to close only when not busy */}
      <div
        className="absolute inset-0 bg-background/70 backdrop-blur-sm animate-in fade-in duration-200"
        onClick={() => !busy && onClose()}
        aria-hidden="true"
      />

      {/* Panel */}
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Upload meeting"
        className="relative z-10 w-full max-w-md overflow-hidden rounded-2xl border border-border/70 bg-card/95 p-6 shadow-2xl shadow-black/50 backdrop-blur-xl animate-in fade-in zoom-in-95 duration-200"
      >
        {/* Ambient glow */}
        <div
          className="pointer-events-none absolute -top-20 left-1/2 h-40 w-40 -translate-x-1/2 rounded-full bg-primary/30 blur-[80px]"
          aria-hidden="true"
        />

        <div className="relative flex items-start justify-between">
          <div className="flex items-center gap-3">
            <div className="flex size-9 items-center justify-center rounded-xl bg-primary/15 ring-1 ring-inset ring-primary/30">
              <UploadCloud className="size-5 text-primary" aria-hidden="true" />
            </div>
            <div className="leading-tight">
              <h2 className="text-sm font-semibold tracking-tight text-foreground">Upload Meeting</h2>
              <p className="text-xs text-muted-foreground">MP3, WAV or M4A · up to 2GB</p>
            </div>
          </div>

          {/* X button — closes dialog when idle/done, cancels when busy */}
          <button
            type="button"
            onClick={busy ? handleCancel : onClose}
            className="flex size-7 items-center justify-center rounded-lg text-muted-foreground transition-colors hover:bg-muted/50 hover:text-foreground"
            aria-label={busy ? "Cancel upload" : "Close"}
          >
            <X className="size-4" aria-hidden="true" />
          </button>
        </div>

        {/* Body */}
        <div className="relative mt-6">

          {/* ── Idle: drop zone ── */}
          {phase === "idle" && (
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => { e.preventDefault(); setDragging(false); handleFiles(e.dataTransfer.files) }}
              className={cn(
                "flex w-full flex-col items-center justify-center gap-3 rounded-2xl border border-dashed px-6 py-10 text-center transition-all duration-300",
                dragging
                  ? "border-primary bg-primary/10 shadow-[0_0_32px_-8px] shadow-primary/50"
                  : "border-border/80 bg-input/30 hover:border-primary/50 hover:bg-input/50",
              )}
            >
              <div className="flex size-12 items-center justify-center rounded-full bg-primary/15 ring-1 ring-inset ring-primary/30">
                <UploadCloud className="size-6 text-primary" aria-hidden="true" />
              </div>
              <div>
                <p className="text-sm font-medium text-foreground">Drop your recording here</p>
                <p className="mt-1 text-xs text-muted-foreground">
                  or <span className="text-primary">browse files</span> to upload
                </p>
              </div>
              <input
                ref={inputRef}
                type="file"
                accept="audio/*"
                className="hidden"
                onChange={(e) => handleFiles(e.target.files)}
              />
            </button>
          )}

          {/* ── Uploading / Analyzing ── */}
          {busy && (
            <div className="rounded-2xl border border-border/70 bg-input/30 px-5 py-6">
              <div className="flex items-center gap-3">
                <div className="flex size-10 items-center justify-center rounded-xl bg-primary/15 ring-1 ring-inset ring-primary/30">
                  <FileAudio className="size-5 text-primary" aria-hidden="true" />
                </div>
                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm font-medium text-foreground">{fileName}</p>
                  <p className="text-xs text-muted-foreground">
                    {phase === "uploading" ? `Uploading · ${progress}%` : "Processing with AI…"}
                  </p>
                </div>
              </div>

              {/* Progress bar */}
              <div className="mt-4 h-2 w-full overflow-hidden rounded-full bg-muted/50">
                <div
                  className="h-full rounded-full bg-primary shadow-[0_0_12px] shadow-primary/50 transition-all duration-300 ease-out"
                  style={{ width: phase === "analyzing" ? "100%" : `${progress}%` }}
                />
              </div>

              {/* Status note + Cancel button */}
              <div className="mt-4 flex items-center justify-between gap-2">
                <div className={cn(
                  "flex flex-1 items-center gap-2 rounded-xl border px-3 py-2.5 text-sm transition-all duration-300",
                  phase === "analyzing"
                    ? "border-primary/40 bg-primary/10 text-foreground"
                    : "border-transparent text-muted-foreground",
                )}>
                  {phase === "analyzing" ? (
                    <Loader2 className="size-4 animate-spin text-primary" aria-hidden="true" />
                  ) : (
                    <Sparkles className="size-4 text-muted-foreground" aria-hidden="true" />
                  )}
                  <span>
                    {phase === "analyzing"
                      ? "Transcribing + generating AI summary… (this takes a minute)"
                      : "Waiting for upload to finish"}
                  </span>
                </div>

                {/* Cancel button — only shown during uploading, not analyzing */}
                {/* During analyzing the backend is already processing — cancelling  */}
                {/* the HTTP connection won't stop the backend job, so we hide it   */}
                {phase === "uploading" && (
                  <button
                    type="button"
                    onClick={handleCancel}
                    className="ml-2 flex-shrink-0 rounded-xl border border-border px-3 py-2 text-xs font-medium text-muted-foreground transition-colors hover:border-destructive/50 hover:bg-destructive/10 hover:text-destructive"
                    aria-label="Cancel upload"
                  >
                    Cancel
                  </button>
                )}
              </div>
            </div>
          )}

          {/* ── Done ── */}
          {phase === "done" && (
            <div className="flex flex-col items-center justify-center gap-3 rounded-2xl border border-border/70 bg-input/30 px-6 py-10 text-center">
              <div className="flex size-12 items-center justify-center rounded-full bg-primary/15 ring-1 ring-inset ring-primary/30">
                <CheckCircle2 className="size-6 text-primary" aria-hidden="true" />
              </div>
              <div>
                <p className="text-sm font-medium text-foreground">Meeting ready!</p>
                <p className="mt-1 text-xs text-muted-foreground">
                  {fileName} has been transcribed and analyzed.
                </p>
              </div>
              <button
                type="button"
                onClick={onUploadComplete}
                className="mt-2 rounded-xl border border-primary/40 bg-primary/15 px-5 py-2 text-sm font-medium text-foreground transition-all duration-300 hover:bg-primary/25"
              >
                View insights
              </button>
            </div>
          )}

          {/* ── Error ── */}
          {phase === "error" && (
            <div className="flex flex-col items-center justify-center gap-3 rounded-2xl border border-destructive/40 bg-destructive/10 px-6 py-10 text-center">
              <AlertCircle className="size-8 text-destructive" aria-hidden="true" />
              <div>
                <p className="text-sm font-medium text-foreground">Upload failed</p>
                <p className="mt-1 text-xs text-muted-foreground">{errorMsg}</p>
              </div>
              <button
                type="button"
                onClick={() => setPhase("idle")}
                className="mt-2 rounded-xl border border-border px-5 py-2 text-sm font-medium text-foreground transition-all duration-300 hover:bg-muted/30"
              >
                Try again
              </button>
            </div>
          )}

        </div>
      </div>
    </div>,
    document.body,
  )
}
