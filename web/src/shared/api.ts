import createClient from 'openapi-fetch'
import type { components, paths } from './schema'
import type { ModCombo, Mode, RecommendRequest } from './types'

const client = createClient<paths>()

export class UnavailableBeatmapError extends Error {
  readonly beatmapId: number

  constructor(beatmapId: number) {
    super(`Beatmap ${beatmapId} is unavailable`)
    this.beatmapId = beatmapId
  }
}

export class RateLimitError extends Error {
  readonly retryAfter: number

  constructor(retryAfter: number) {
    super('Too many requests')
    this.retryAfter = retryAfter
  }
}

const defaultRetryAfter = 10

export const retryWhenRateLimited = {
  retry: (failures: number, error: Error) => error instanceof RateLimitError && failures < 3,
  retryDelay: (_failures: number, error: Error) => (error instanceof RateLimitError ? error.retryAfter : defaultRetryAfter) * 1000,
}

type Reply<T> = { data?: T, error?: unknown, response: Response }

async function unwrap<T>(reply: Reply<T> | Promise<Reply<T>>): Promise<T> {
  const { data, error, response } = await reply
  if (response.ok) {
    return data as T
  }
  if (response.status === 429) {
    throw new RateLimitError(Number(response.headers.get('Retry-After')) || defaultRetryAfter)
  }
  const { detail, beatmap_id: beatmapId } = Object(error) as { detail?: unknown, beatmap_id?: number }
  if (beatmapId !== undefined) {
    throw new UnavailableBeatmapError(beatmapId)
  }
  throw new Error(typeof detail === 'string' ? detail : `Request failed with ${response.status}`)
}

export function recommendBeatmaps(body: RecommendRequest, signal: AbortSignal) {
  return unwrap(client.POST('/api/recommend', { body, signal }))
}

export function fetchDefaultRecommendations(mode: Mode, mods: ModCombo | undefined, seed: number, signal: AbortSignal) {
  return unwrap(client.GET('/api/recommend', { signal, params: { query: { mode, mods, seed } } }))
}

export function fetchHistograms(mode: Mode, mods: ModCombo) {
  return unwrap(client.GET('/api/histograms/{mode}', { params: { path: { mode }, query: { mods } } }))
}

export function fetchMyGroups(mode: Mode, signal: AbortSignal) {
  return unwrap(client.GET('/api/me/groups', { signal, params: { query: { mode } } }))
}

export function logout() {
  return unwrap(client.POST('/api/auth/logout'))
}

const sessionHintCookie = 'bobert_logged_in'

export async function fetchSession(): Promise<components['schemas']['Session'] | null> {
  if (!document.cookie.split('; ').some((cookie) => cookie.startsWith(`${sessionHintCookie}=`))) {
    return null
  }
  const reply = await client.GET('/api/me')
  if (reply.response.status === 401) {
    document.cookie = `${sessionHintCookie}=; Path=/; Max-Age=0; SameSite=Lax`
    return null
  }
  return unwrap(reply)
}
