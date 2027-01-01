import createClient from 'openapi-fetch'
import type { components, paths } from './schema'
import type { Histogram, ModCombo, Mode, RecommendRequest } from './types'

const client = createClient<paths>()
type Schemas = components['schemas']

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

function requestError(error: unknown, response: Response): Error {
  if (response.status === 429) {
    return new RateLimitError(Number(response.headers.get('Retry-After')) || defaultRetryAfter)
  }
  const detail = (error as { detail?: unknown } | undefined)?.detail
  return new Error(typeof detail === 'string' ? detail : `Request failed with ${response.status}`)
}

export async function recommendBeatmaps(body: RecommendRequest, signal?: AbortSignal): Promise<Schemas['RecommendResponse']> {
  const { data, error, response } = await client.POST('/api/recommend', {
    body: { ...body, mode: undefined },
    signal,
  })
  const unavailable = String((error as { detail?: unknown } | undefined)?.detail ?? '').match(/^beatmap (\d+) is unavailable$/)
  if (response.status === 404 && unavailable) {
    throw new UnavailableBeatmapError(Number(unavailable[1]))
  }
  if (!data) {
    throw requestError(error, response)
  }

  return data
}

export async function fetchDefaultRecommendations(mode: Mode, mods: ModCombo | undefined, seed: number, signal?: AbortSignal): Promise<Schemas['DefaultRecommendResponse']> {
  const { data, error, response } = await client.GET('/api/recommend', { signal, params: { query: { mode, mods, seed } } })
  if (!data) {
    throw requestError(error, response)
  }

  return data
}

export async function fetchHistograms(mode: Mode, mods: ModCombo): Promise<Record<string, Histogram>> {
  const { data, error, response } = await client.GET('/api/histograms/{mode}', { params: { path: { mode }, query: { mods } } })
  if (!data) {
    throw requestError(error, response)
  }

  return data
}

const SESSION_HINT_COOKIE = 'bobert_logged_in'

function hasSessionHint(): boolean {
  return document.cookie.split('; ').some((cookie) => cookie.startsWith(`${SESSION_HINT_COOKIE}=`))
}

export async function fetchSession(): Promise<Schemas['Session'] | null> {
  if (!hasSessionHint()) return null
  const { data, error, response } = await client.GET('/api/me')
  if (response.status === 401) {
    document.cookie = `${SESSION_HINT_COOKIE}=; Path=/; Max-Age=0; SameSite=Lax`
    return null
  }
  if (!data) throw requestError(error, response)
  return data
}

export async function fetchMyGroups(mode: Mode, signal?: AbortSignal): Promise<Schemas['GroupResponse']> {
  const { data, error, response } = await client.GET('/api/me/groups', { signal, params: { query: { mode } } })
  if (!data) {
    throw requestError(error, response)
  }

  return data
}

export async function logout(): Promise<void> {
  const { error, response } = await client.POST('/api/auth/logout')
  if (!response.ok) {
    throw requestError(error, response)
  }
}
