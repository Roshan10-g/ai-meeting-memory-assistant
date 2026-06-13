const BASE_URL = "http://localhost:8000"
const TOKEN_KEY = "meeting_memory_token"

export type MeetingSummary = {
  overview: string
  key_points: string[]
  action_items: { owner: string; task: string; deadline: string }[]
  decisions: string[]
  participants: string[]
}

export type Meeting = {
  meeting_id: string
  filename: string
  uploaded_at: string
  summary: MeetingSummary
}

export type AskResponse = {
  question: string
  answer: string
  sources: { chunk_id: string; timestamp: number; distance: number }[]
}

export type User = {
  user_id: string
  email: string
}

export type AuthResponse = {
  access_token: string
  token_type: "bearer"
  user: User
}

export function getToken() {
  if (typeof window === "undefined") return null
  return window.localStorage.getItem(TOKEN_KEY)
}

export function setToken(token: string) {
  window.localStorage.setItem(TOKEN_KEY, token)
}

export function clearToken() {
  window.localStorage.removeItem(TOKEN_KEY)
}

function authHeaders(): HeadersInit {
  const token = getToken()
  return token ? { Authorization: `Bearer ${token}` } : {}
}

function requireToken() {
  const token = getToken()
  if (!token) throw new Error("Not authenticated")
  return token
}

async function handleJson<T>(res: Response): Promise<T> {
  if (res.status === 401) {
    clearToken()
    throw new Error("Authentication required")
  }

  if (!res.ok) {
    const payload = await res.json().catch(() => null)
    throw new Error(payload?.detail || "Request failed")
  }

  return res.json()
}

export async function signup(email: string, password: string): Promise<AuthResponse> {
  const res = await fetch(`${BASE_URL}/auth/signup`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  })
  const data = await handleJson<AuthResponse>(res)
  setToken(data.access_token)
  return data
}

export async function login(email: string, password: string): Promise<AuthResponse> {
  const res = await fetch(`${BASE_URL}/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  })
  const data = await handleJson<AuthResponse>(res)
  setToken(data.access_token)
  return data
}

export async function fetchCurrentUser(): Promise<User> {
  const res = await fetch(`${BASE_URL}/auth/me`, {
    headers: authHeaders(),
  })
  return handleJson<User>(res)
}

export async function fetchMeetings(): Promise<Meeting[]> {
  const res = await fetch(`${BASE_URL}/meetings`, {
    headers: authHeaders(),
  })
  return handleJson<Meeting[]>(res)
}

export async function fetchMeeting(meetingId: string): Promise<Meeting> {
  const res = await fetch(`${BASE_URL}/meetings/${meetingId}`, {
    headers: authHeaders(),
  })
  return handleJson<Meeting>(res)
}

export async function deleteMeeting(meetingId: string): Promise<void> {
  const res = await fetch(`${BASE_URL}/meetings/${meetingId}`, {
    method: "DELETE",
    headers: authHeaders(),
  })
  if (res.status === 401) {
    clearToken()
    throw new Error("Authentication required")
  }
  if (!res.ok) throw new Error("Failed to delete meeting")
}

export async function uploadMeeting(
  file: File,
  onProgress?: (percent: number) => void,
  xhrRef?: React.MutableRefObject<XMLHttpRequest | null>,  // ← NEW: lets caller abort
): Promise<{ meeting_id: string; filename: string; summary: MeetingSummary }> {
  return new Promise((resolve, reject) => {
    const formData = new FormData()
    formData.append("file", file)

    const xhr = new XMLHttpRequest()

    // Expose xhr to caller so they can call xhr.abort() to cancel
    if (xhrRef) xhrRef.current = xhr

    xhr.upload.addEventListener("progress", (e) => {
      if (e.lengthComputable && onProgress) {
        const percent = Math.round((e.loaded / e.total) * 100)
        onProgress(percent)
      }
    })

    xhr.addEventListener("load", () => {
      if (xhrRef) xhrRef.current = null   // clean up ref on completion
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(JSON.parse(xhr.responseText))
      } else if (xhr.status === 401) {
        clearToken()
        reject(new Error("Authentication required"))
      } else {
        try {
          const payload = JSON.parse(xhr.responseText)
          reject(new Error(payload?.detail || `Upload failed: ${xhr.statusText}`))
        } catch {
          reject(new Error(`Upload failed: ${xhr.statusText}`))
        }
      }
    })

    xhr.addEventListener("error", () => {
      if (xhrRef) xhrRef.current = null
      reject(new Error("Upload failed"))
    })

    xhr.addEventListener("abort", () => {
      if (xhrRef) xhrRef.current = null
      // Reject with a special message so the component can distinguish
      // cancel from a real error and show idle instead of error state
      reject(new Error("cancelled"))
    })

    xhr.open("POST", `${BASE_URL}/upload`)
    xhr.setRequestHeader("Authorization", `Bearer ${requireToken()}`)
    xhr.send(formData)
  })
}

export async function askQuestion(
  meetingId: string,
  question: string
): Promise<AskResponse> {
  const res = await fetch(`${BASE_URL}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ meeting_id: meetingId, question }),
  })
  return handleJson<AskResponse>(res)
}

export function getAudioUrl(meetingId: string): string {
  const token = getToken()
  const query = token ? `?token=${encodeURIComponent(token)}` : ""
  return `${BASE_URL}/audio/${meetingId}${query}`
}